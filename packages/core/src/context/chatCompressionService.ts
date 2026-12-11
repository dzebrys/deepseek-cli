/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Content } from '@google/genai';
import type { Config } from '../config/config.js';
import type { GeminiChat } from '../core/geminiChat.js';
import { type ChatCompressionInfo, CompressionStatus } from '../core/turn.js';
import { tokenLimit } from '../core/tokenLimits.js';
import { getCompressionPrompt } from '../core/prompts.js';
import { getResponseText } from '../utils/partUtils.js';
import { logChatCompression } from '../telemetry/loggers.js';
import { makeChatCompressionEvent, LlmRole } from '../telemetry/types.js';
import {
  saveTruncatedToolOutput,
  formatTruncatedToolOutput,
} from '../utils/fileUtils.js';
import { debugLogger } from '../utils/debugLogger.js';
import { getInitialChatHistory } from '../utils/environmentContext.js';
import {
  calculateRequestTokenCount,
  estimateTokenCountSync,
} from '../utils/tokenCalculation.js';
import {
  DEFAULT_GEMINI_FLASH_LITE_MODEL,
  DEFAULT_GEMINI_FLASH_MODEL,
  DEFAULT_GEMINI_MODEL,
  PREVIEW_GEMINI_MODEL,
  PREVIEW_GEMINI_FLASH_MODEL,
  PREVIEW_GEMINI_3_1_MODEL,
  PREVIEW_GEMINI_FLASH_LITE_MODEL,
} from '../config/models.js';
import { PreCompressTrigger } from '../hooks/types.js';

/**
 * Default threshold for compression token count as a fraction of the model's
 * token limit. If the chat history exceeds this threshold, it will be compressed.
 */
const DEFAULT_COMPRESSION_TOKEN_THRESHOLD = 0.85;

/**
 * The fraction of the latest chat history to keep. A value of 0.3
 * means that only the last 30% of the chat history will be kept after compression.
 */
const COMPRESSION_PRESERVE_THRESHOLD = 0.3;

/**
 * Fallback preservation threshold used when the default budget leaves the
 * resulting prompt above the model's token limit. Keeping less recent history
 * gives a single compression pass a real chance to make the prompt sendable
 * again instead of reporting a near-no-op as success.
 */
const COMPRESSION_AGGRESSIVE_PRESERVE_THRESHOLD = 0.1;

/**
 * Preservation budgets to attempt, in order. Each entry is tried only if the
 * previous one failed to bring the prompt under the model's token limit.
 */
const COMPRESSION_PRESERVE_THRESHOLDS = [
  COMPRESSION_PRESERVE_THRESHOLD,
  COMPRESSION_AGGRESSIVE_PRESERVE_THRESHOLD,
] as const;

/**
 * The budget for function response tokens in the preserved history.
 */
const COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET = 50_000;

/**
 * Post-compression target as a fraction of the model's token limit.
 *
 * Compression keeps a fraction of the *current* history, so the size it lands
 * on drifts upward every time the session overshoots the trigger (a turn that
 * dumps a large tool result, or a summary that grew). That ratchet eventually
 * leaves the context above the window with no way back. Pinning the result to a
 * fixed budget instead means the kept tail shrinks automatically as the summary
 * grows or as the history balloons, which keeps a stable amount of headroom
 * before the next compression.
 */
const COMPRESSION_TARGET_TOKEN_RATIO = 0.5;

/**
 * Returns the index of the oldest item to keep when compressing. May return
 * contents.length which indicates that everything should be compressed.
 *
 * Exported for testing purposes.
 */
export function findCompressSplitPoint(
  contents: Content[],
  fraction: number,
): number {
  if (fraction <= 0 || fraction >= 1) {
    throw new Error('Fraction must be between 0 and 1');
  }

  const charCounts = contents.map((content) => JSON.stringify(content).length);
  const totalCharCount = charCounts.reduce((a, b) => a + b, 0);
  const targetCharCount = totalCharCount * fraction;

  let lastSplitPoint = 0; // 0 is always valid (compress nothing)
  let cumulativeCharCount = 0;
  for (let i = 0; i < contents.length; i++) {
    const content = contents[i];
    if (
      content.role === 'user' &&
      !content.parts?.some((part) => !!part.functionResponse)
    ) {
      if (cumulativeCharCount >= targetCharCount) {
        return i;
      }
      lastSplitPoint = i;
    }
    cumulativeCharCount += charCounts[i];
  }

  // We found no split points after targetCharCount.
  // Check if it's safe to compress everything.
  const lastContent = contents[contents.length - 1];
  if (
    lastContent?.role === 'model' &&
    !lastContent?.parts?.some((part) => part.functionCall)
  ) {
    return contents.length;
  }

  // Can't compress everything so just compress at last splitpoint.
  return lastSplitPoint;
}

export function modelStringToModelConfigAlias(model: string): string {
  if (model.startsWith('deepseek-')) {
    return model;
  }
  switch (model) {
    case PREVIEW_GEMINI_MODEL:
    case PREVIEW_GEMINI_3_1_MODEL:
      return 'chat-compression-3-pro';
    case PREVIEW_GEMINI_FLASH_MODEL:
      return 'chat-compression-3-flash';
    case PREVIEW_GEMINI_FLASH_LITE_MODEL:
    // fallthrough
    case DEFAULT_GEMINI_FLASH_LITE_MODEL:
      return 'chat-compression-3.1-flash-lite';
    case 'gemini-2.5-flash-lite':
      return 'chat-compression-2.5-flash-lite';
    case DEFAULT_GEMINI_MODEL:
      return 'chat-compression-2.5-pro';
    case DEFAULT_GEMINI_FLASH_MODEL:
      return 'chat-compression-2.5-flash';
    default:
      return 'chat-compression-default';
  }
}

/**
 * Processes the chat history to ensure function responses don't exceed a specific token budget.
 *
 * This function implements a "Reverse Token Budget" strategy:
 * 1. It iterates through the history from the most recent turn to the oldest.
 * 2. It keeps a running tally of tokens used by function responses.
 * 3. Recent tool outputs are preserved in full to maintain high-fidelity context for the current turn.
 * 4. Once the budget (COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET) is exceeded, any older large
 *    tool responses are truncated to their last 30 lines and saved to a temporary file.
 *
 * This ensures that compression effectively reduces context size even when recent turns
 * contain massive tool outputs (like large grep results or logs).
 */
async function truncateHistoryToBudget(
  history: readonly Content[],
  config: Config,
): Promise<Content[]> {
  let functionResponseTokenCounter = 0;
  const truncatedHistory: Content[] = [];

  // Iterate backwards: newest messages first to prioritize their context.
  for (let i = history.length - 1; i >= 0; i--) {
    const content = history[i];
    const newParts = [];

    if (content.parts) {
      // Process parts of the message backwards as well.
      for (let j = content.parts.length - 1; j >= 0; j--) {
        const part = content.parts[j];

        if (part.functionResponse) {
          const responseObj = part.functionResponse.response;
          // Ensure we have a string representation to truncate.
          // If the response is an object, we try to extract a primary string field (output or content).
          let contentStr: string;
          if (typeof responseObj === 'string') {
            contentStr = responseObj;
          } else if (responseObj && typeof responseObj === 'object') {
            if (
              'output' in responseObj &&
              // eslint-disable-next-line no-restricted-syntax
              typeof responseObj['output'] === 'string'
            ) {
              contentStr = responseObj['output'];
            } else if (
              'content' in responseObj &&
              // eslint-disable-next-line no-restricted-syntax
              typeof responseObj['content'] === 'string'
            ) {
              contentStr = responseObj['content'];
            } else {
              contentStr = JSON.stringify(responseObj, null, 2);
            }
          } else {
            contentStr = JSON.stringify(responseObj, null, 2);
          }

          const tokens = estimateTokenCountSync([{ text: contentStr }]);

          if (
            functionResponseTokenCounter + tokens >
            COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET
          ) {
            try {
              // Budget exceeded: Truncate this response.
              const { outputFile } = await saveTruncatedToolOutput(
                contentStr,
                part.functionResponse.name ?? 'unknown_tool',
                config.getNextCompressionTruncationId(),
                config.storage.getProjectTempDir(),
              );

              const truncatedMessage = formatTruncatedToolOutput(
                contentStr,
                outputFile,
                config.getTruncateToolOutputThreshold(),
              );

              newParts.unshift({
                functionResponse: {
                  // eslint-disable-next-line @typescript-eslint/no-misused-spread
                  ...part.functionResponse,
                  response: { output: truncatedMessage },
                },
              });

              // Count the small truncated placeholder towards the budget.
              functionResponseTokenCounter += estimateTokenCountSync([
                { text: truncatedMessage },
              ]);
            } catch (error) {
              // Fallback: if truncation fails, keep the original part to avoid data loss in the chat.
              debugLogger.debug('Failed to truncate history to budget:', error);
              newParts.unshift(part);
              functionResponseTokenCounter += tokens;
            }
          } else {
            // Within budget: keep the full response.
            functionResponseTokenCounter += tokens;
            newParts.unshift(part);
          }
        } else {
          // Non-tool response part: always keep.
          newParts.unshift(part);
        }
      }
    }

    // Reconstruct the message with processed (potentially truncated) parts.
    truncatedHistory.unshift({ ...content, parts: newParts });
  }

  return truncatedHistory;
}

export class ChatCompressionService {
  async compress(
    chat: GeminiChat,
    promptId: string,
    force: boolean,
    model: string,
    config: Config,
    hasFailedCompressionAttempt: boolean,
    abortSignal?: AbortSignal,
  ): Promise<{ newHistory: Content[] | null; info: ChatCompressionInfo }> {
    const curatedHistory = chat.getHistory(true);

    // Regardless of `force`, don't do anything if the history is empty.
    if (curatedHistory.length === 0) {
      return {
        newHistory: null,
        info: {
          originalTokenCount: 0,
          newTokenCount: 0,
          compressionStatus: CompressionStatus.NOOP,
        },
      };
    }

    // Fire PreCompress hook before compression
    // This fires for both manual and auto compression attempts
    const trigger = force ? PreCompressTrigger.Manual : PreCompressTrigger.Auto;
    await config.getHookSystem()?.firePreCompressEvent(trigger);

    const originalTokenCount = chat.getLastPromptTokenCount();

    // Don't compress if not forced and we are under the limit.
    if (!force) {
      const threshold =
        (await config.getCompressionThreshold()) ??
        DEFAULT_COMPRESSION_TOKEN_THRESHOLD;
      if (originalTokenCount < threshold * tokenLimit(model)) {
        return {
          newHistory: null,
          info: {
            originalTokenCount,
            newTokenCount: originalTokenCount,
            compressionStatus: CompressionStatus.NOOP,
          },
        };
      }
    }

    // Apply token-based truncation to the entire history before splitting.
    // This ensures that even the "to compress" portion is within safe limits for the summarization model.
    const truncatedHistory = await truncateHistoryToBudget(
      curatedHistory,
      config,
    );

    // If summarization previously failed (and not forced), we only rely on truncation.
    // We do NOT attempt to invoke the LLM for summarization again to avoid repeated failures/costs.
    if (hasFailedCompressionAttempt && !force) {
      const truncatedTokenCount = estimateTokenCountSync(
        truncatedHistory.flatMap((c) => c.parts || []),
      );

      // If truncation reduced the size, we consider it a successful "compression" (truncation only).
      if (truncatedTokenCount < originalTokenCount) {
        return {
          newHistory: truncatedHistory,
          info: {
            originalTokenCount,
            newTokenCount: truncatedTokenCount,
            compressionStatus: CompressionStatus.CONTENT_TRUNCATED,
          },
        };
      }

      return {
        newHistory: null,
        info: {
          originalTokenCount,
          newTokenCount: originalTokenCount,
          compressionStatus: CompressionStatus.NOOP,
        },
      };
    }

    const limit = tokenLimit(model);
    // A non-positive limit means we cannot tell whether the result fits (the
    // model is unknown). Treat it as "unknown" and keep the historic behaviour
    // of accepting any reduction.
    const hasKnownLimit = limit > 0;

    // `originalTokenCount` comes from the API's usage metadata, so it includes
    // the system instruction and tool declarations. Those are not part of the
    // history we rewrite and cannot be measured from it, so we keep that
    // unchanged part and only substitute the change we made to the history.
    // Otherwise the new count would omit the static prefix and make every
    // compression look smaller than the prompt really is.
    const historyTokensBefore = estimateTokenCountSync(
      curatedHistory.flatMap((c) => c.parts || []),
    );
    const staticTokenCount = Math.max(
      0,
      originalTokenCount - historyTokensBefore,
    );
    const historyTokenCount = (history: readonly Content[]) =>
      estimateTokenCountSync(history.flatMap((c) => c.parts || []));

    // Try progressively more aggressive preservation budgets. The first attempt
    // keeps the default share of recent history. If the result still does not
    // fit the model window we retry keeping less, so that a single compression
    // pass has a real chance to make the prompt sendable again instead of
    // reporting a near-no-op as success.
    let bestHistory: Content[] | null = null;
    let bestTokenCount = originalTokenCount;
    let attemptedSummary = false;
    let sawEmptySummary = false;
    let previousSplitPoint = -1;

    for (const preserveThreshold of COMPRESSION_PRESERVE_THRESHOLDS) {
      const splitPoint = findCompressSplitPoint(
        truncatedHistory,
        1 - preserveThreshold,
      );

      // Nothing is compressible at this budget, or this budget produced the
      // same split as the previous one (retrying would be a wasted LLM call).
      if (splitPoint === 0 || splitPoint === previousSplitPoint) {
        continue;
      }
      previousSplitPoint = splitPoint;

      const historyToCompressTruncated = truncatedHistory.slice(0, splitPoint);
      const historyToKeepTruncated = truncatedHistory.slice(splitPoint);

      // High Fidelity Decision: Should we send the original or truncated history to the summarizer?
      const originalHistoryToCompress = curatedHistory.slice(0, splitPoint);
      const originalToCompressTokenCount = estimateTokenCountSync(
        originalHistoryToCompress.flatMap((c) => c.parts || []),
      );

      const historyForSummarizer =
        originalToCompressTokenCount < limit
          ? originalHistoryToCompress
          : historyToCompressTruncated;

      const hasPreviousSnapshot = historyForSummarizer.some((c) =>
        c.parts?.some((p) => p.text?.includes('<state_snapshot>')),
      );

      const anchorInstruction = hasPreviousSnapshot
        ? 'A previous <state_snapshot> exists in the history. You MUST integrate all still-relevant information from that snapshot into the new one, updating it with the more recent events. Do not lose established constraints or critical knowledge. Copy every <decisions> and <user_messages> entry forward verbatim. If the previous snapshot lists a question as open and the history contains an answer, the answer wins: record it in <decisions> and stop listing the question as open.'
        : 'Generate a new <state_snapshot> based on the provided history.';

      attemptedSummary = true;
      const summaryResponse = await config.getBaseLlmClient().generateContent({
        modelConfigKey: { model: modelStringToModelConfigAlias(model) },
        contents: [
          ...historyForSummarizer,
          {
            role: 'user',
            parts: [
              {
                text: `${anchorInstruction}\n\nFirst, reason in your scratchpad. Then, generate the updated <state_snapshot>.`,
              },
            ],
          },
        ],
        systemInstruction: { text: getCompressionPrompt(config) },
        promptId,
        // TODO(joshualitt): wire up a sensible abort signal,
        abortSignal: abortSignal ?? new AbortController().signal,
        role: LlmRole.UTILITY_COMPRESSOR,
      });
      const finalSummary = (getResponseText(summaryResponse) ?? '').trim();

      if (!finalSummary) {
        sawEmptySummary = true;
        continue;
      }

      const extraHistory: Content[] = [
        {
          role: 'user',
          parts: [{ text: finalSummary }],
        },
        {
          role: 'model',
          parts: [
            {
              text: 'Acknowledged. The message above is the compressed <state_snapshot>, not a user message. Continue the task from it.',
            },
          ],
        },
        ...historyToKeepTruncated,
      ];

      // Historic inflate guard: measure the rewritten history the same way the
      // previous implementation did (environment context included, static
      // prefix excluded), so its meaning is unchanged.
      const fullNewHistory = await getInitialChatHistory(config, extraHistory);
      const newTokenCount = await calculateRequestTokenCount(
        fullNewHistory.flatMap(
          (c) => ('content' in c ? c.content.parts : c.parts) || [],
        ),
        config.getContentGenerator(),
        model,
      );

      // The fit check needs the whole prompt, not just the history we rewrote:
      // keep the static part (system instruction, tool declarations, ...) from
      // the API-reported total and add the new history to it. Otherwise every
      // compression looks smaller than the prompt really is.
      const projectedTokenCount =
        staticTokenCount + historyTokenCount(extraHistory);

      if (newTokenCount > originalTokenCount) {
        // This budget inflated the history; a more aggressive one may still help.
        continue;
      }

      // Candidate selection is by projected prompt size, but a candidate is
      // never rejected merely for being larger than the original history: the
      // inflate guard above decides that, on the historic basis.
      if (bestHistory === null || projectedTokenCount < bestTokenCount) {
        bestHistory = extraHistory;
        bestTokenCount = projectedTokenCount;
      }

      if (!hasKnownLimit || projectedTokenCount < limit) {
        // The prompt now fits (or the limit is unknown), so there is no reason
        // to preserve even less history.
        break;
      }
    }

    if (!attemptedSummary) {
      return {
        newHistory: null,
        info: {
          originalTokenCount,
          newTokenCount: originalTokenCount,
          compressionStatus: CompressionStatus.NOOP,
        },
      };
    }

    if (!bestHistory) {
      logChatCompression(
        config,
        makeChatCompressionEvent({
          tokens_before: originalTokenCount,
          tokens_after: originalTokenCount, // No change since it failed
        }),
      );
      return {
        newHistory: null,
        info: {
          originalTokenCount,
          newTokenCount: originalTokenCount,
          compressionStatus: sawEmptySummary
            ? CompressionStatus.COMPRESSION_FAILED_EMPTY_SUMMARY
            : CompressionStatus.COMPRESSION_FAILED_INFLATED_TOKEN_COUNT,
        },
      };
    }

    // Summarising keeps a fraction of the *current* history, so the size it
    // lands on drifts upward every time the session overshoots the trigger.
    // Left alone that ratchet ends with the context above the window and no way
    // back. Trim the oldest preserved turns in place until the projected prompt
    // fits a fixed budget, so the floor stays put across cycles.
    //
    // Those turns are dropped rather than summarised: re-summarising would cost
    // another model call on a path we may hit on every turn, and this only runs
    // after the aggressive pass already failed to reach the budget, so at that
    // point the session is genuinely out of room.
    const target = hasKnownLimit
      ? Math.floor(limit * COMPRESSION_TARGET_TOKEN_RATIO)
      : undefined;

    let finalHistory = bestHistory;
    let finalTokenCount = bestTokenCount;

    if (target !== undefined && bestTokenCount > target) {
      const [summaryTurn, ackTurn, ...preservedTail] = bestHistory;
      const summaryTokenCount = historyTokenCount([summaryTurn, ackTurn]);
      const minimumTokenCount = staticTokenCount + summaryTokenCount;

      // Only trim when the budget is actually reachable, otherwise we would
      // discard history and still not fit.
      if (minimumTokenCount < limit) {
        const tailTokenCounts = preservedTail.map((content) =>
          historyTokenCount([content]),
        );
        let remainingTokens = tailTokenCounts.reduce((a, b) => a + b, 0);
        let withinTarget: number | undefined;
        let withinLimit: number | undefined;

        for (let i = 0; i <= preservedTail.length; i++) {
          if (i > 0) {
            remainingTokens -= tailTokenCounts[i - 1];
          }

          // A cut is only legal where the kept history starts with a user text
          // turn, so a tool result can never lose the call that produced it.
          const isSafeBoundary =
            i === preservedTail.length ||
            (preservedTail[i].role === 'user' &&
              !preservedTail[i].parts?.some((p) => !!p.functionResponse));
          if (!isSafeBoundary) {
            continue;
          }

          const projected =
            staticTokenCount + summaryTokenCount + remainingTokens;
          if (projected <= target && withinTarget === undefined) {
            withinTarget = i;
          }
          if (projected < limit && withinLimit === undefined) {
            withinLimit = i;
          }
          if (withinTarget !== undefined && withinLimit !== undefined) {
            break;
          }
        }

        const trimTo = withinTarget ?? withinLimit;
        if (trimTo !== undefined) {
          const trimmedTail = preservedTail.slice(trimTo);
          finalHistory = [summaryTurn, ackTurn, ...trimmedTail];
          finalTokenCount =
            staticTokenCount +
            summaryTokenCount +
            historyTokenCount(trimmedTail);
        }
      }
    }

    logChatCompression(
      config,
      makeChatCompressionEvent({
        tokens_before: originalTokenCount,
        tokens_after: finalTokenCount,
      }),
    );

    if (hasKnownLimit && finalTokenCount >= limit) {
      // The history shrank but still does not fit the model's window. Report
      // this honestly: summarization cannot free any more space, so callers
      // must stop retrying it and tell the user the context is too large.
      // `newHistory` is returned because it is strictly smaller than the
      // current history, so the caller should still adopt it.
      return {
        newHistory: finalHistory,
        info: {
          originalTokenCount,
          newTokenCount: finalTokenCount,
          compressionStatus:
            CompressionStatus.COMPRESSION_FAILED_INSUFFICIENT_REDUCTION,
        },
      };
    }

    return {
      newHistory: finalHistory,
      info: {
        originalTokenCount,
        newTokenCount: finalTokenCount,
        compressionStatus: CompressionStatus.COMPRESSED,
      },
    };
  }
}
