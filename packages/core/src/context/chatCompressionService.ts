/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Content, Part } from '@google/genai';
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
  DEFAULT_GEMINI_MODEL,
  PREVIEW_GEMINI_MODEL,
  PREVIEW_GEMINI_FLASH_MODEL,
  PREVIEW_GEMINI_3_1_MODEL,
  PREVIEW_GEMINI_FLASH_LITE_MODEL,
  BASE_GEMINI_FLASH_MODEL,
  LATEST_GEMINI_FLASH_MODEL,
  LEGACY_CCPA_FLASH_MODEL,
  BASE_GEMINI_FLASH_LITE_MODEL,
  LATEST_GEMINI_FLASH_LITE_MODEL,
} from '../config/models.js';
import { PreCompressTrigger } from '../hooks/types.js';

/**
 * Default threshold for compression token count as a fraction of the model's
 * token limit. If the chat history exceeds this threshold, it will be compressed.
 */
export const DEFAULT_COMPRESSION_TOKEN_THRESHOLD = 0.85;

/**
 * Number of recent tool response turns that must be preserved at full fidelity.
 */
export const RECENT_TURNS_PROTECTED = 3;

/**
 * Tools that retrieve file content, documentation, or search results whose outputs
 * are essential for multi-step reasoning and must be exempted from collapsing into snippets.
 */
export const RETRIEVAL_TOOL_NAMES_EXEMPT_FROM_COLLAPSE: ReadonlySet<string> =
  new Set([
    'read_file',
    'read_many_files',
    'get_internal_docs',
    'read_mcp_resource',
    'grep',
    'rip_grep',
    'glob',
    'search_file_content',
    'find_files',
  ]);

export function isExemptRetrievalTool(
  toolName?: string,
  exemptTools: ReadonlySet<string> = RETRIEVAL_TOOL_NAMES_EXEMPT_FROM_COLLAPSE,
): boolean {
  if (!toolName) {
    return false;
  }
  const normalized = toolName.toLowerCase();
  if (exemptTools.has(normalized)) {
    return true;
  }
  return (
    normalized.endsWith('read_file') ||
    normalized.endsWith('read_files') ||
    normalized.endsWith('read_many_files') ||
    normalized.endsWith('read_resource')
  );
}

export const COLLAPSED_FUNCTION_RESPONSE_MAX_BYTES = 2048; // 2 KB

/**
 * Maximum cumulative bytes of older retrieval tool outputs (beyond the recent protected
 * turns) that may remain uncollapsed before older retrieval turns are also collapsed.
 */
export const MAX_EXEMPT_RETRIEVAL_HISTORY_BYTES = 64 * 1024; // 64 KB

/**
 * History byte size threshold at which older function responses are collapsed
 * even if estimated token counts have not yet reached the model compression threshold.
 */
export const COLLAPSE_HISTORY_BYTE_THRESHOLD = 256 * 1024; // 256 KB

/** Minimum bytes to reclaim before rewriting history for memory pressure alone. */
export const COLLAPSE_MIN_RECLAIMABLE_BYTES = 128 * 1024;

export interface CollapseOlderFunctionResponsesOptions {
  maxBytesPerOldResponse?: number;
  segmenter?: Intl.Segmenter;
  protectedTurns?: number;
  exemptTools?: ReadonlySet<string>;
  minReclaimableBytes?: number;
}

const OMITTED_BINARY_MESSAGE =
  '[Binary content omitted from previous turn to conserve memory]';

function formatCollapsedOutputMarker(omittedBytes: number): string {
  return `\n... [Tool output collapsed from previous turn: ${omittedBytes} bytes omitted to conserve memory] ...`;
}

const COLLAPSED_OUTPUT_MARKER_REGEX =
  /\n\.\.\. \[Tool output collapsed from previous turn: (\d+) bytes omitted to conserve memory\] \.\.\.$/;

function calculateFunctionResponsePartsByteSize(
  parts?: readonly Part[],
): number {
  let bytes = 0;
  for (const part of parts ?? []) {
    if (typeof part?.text === 'string') {
      bytes += Buffer.byteLength(part.text, 'utf8');
    }
    if (part?.inlineData?.data) {
      bytes += Buffer.byteLength(part.inlineData.data, 'utf8');
    }
  }
  return bytes;
}

/**
 * Computes the total byte size of text and payload content across all turns in history.
 */
export function calculateHistoryByteSize(history: readonly Content[]): number {
  let bytes = 0;
  for (const turn of history) {
    if (turn.parts) {
      for (const part of turn.parts) {
        if (part.text) {
          bytes += Buffer.byteLength(part.text, 'utf8');
        }
        if (part.functionResponse?.response) {
          const resp = part.functionResponse.response;
          if (typeof resp === 'string') {
            bytes += Buffer.byteLength(resp, 'utf8');
          } else if (typeof resp === 'object' && resp !== null) {
            try {
              bytes += Buffer.byteLength(JSON.stringify(resp), 'utf8');
            } catch {
              // ignore JSON errors
            }
          }
        }
        bytes += calculateFunctionResponsePartsByteSize(
          part.functionResponse?.parts,
        );
        if (part.inlineData?.data) {
          bytes += Buffer.byteLength(part.inlineData.data, 'utf8');
        }
      }
    }
  }
  return bytes;
}

const defaultGraphemeSegmenter = new Intl.Segmenter(undefined, {
  granularity: 'grapheme',
});

/**
 * Collapses detailed logs in older functionResponse payloads from completed previous turns.
 * The most recent N tool response turns (default 3) and recent retrieval tools (within
 * MAX_EXEMPT_RETRIEVAL_HISTORY_BYTES) are preserved intact for immediate context fidelity
 * and multi-step reasoning.
 */
export function collapseOlderFunctionResponses(
  history: Content[],
  maxBytesOrOptions?: number | CollapseOlderFunctionResponsesOptions,
  segmenter?: Intl.Segmenter,
  protectedTurns?: number,
  exemptTools?: ReadonlySet<string>,
): Content[];
export function collapseOlderFunctionResponses(
  history: readonly Content[],
  maxBytesOrOptions?: number | CollapseOlderFunctionResponsesOptions,
  segmenter?: Intl.Segmenter,
  protectedTurns?: number,
  exemptTools?: ReadonlySet<string>,
): readonly Content[];
export function collapseOlderFunctionResponses(
  history: readonly Content[],
  maxBytesOrOptions?: number | CollapseOlderFunctionResponsesOptions,
  segmenter: Intl.Segmenter = defaultGraphemeSegmenter,
  protectedTurns: number = RECENT_TURNS_PROTECTED,
  exemptTools: ReadonlySet<string> = RETRIEVAL_TOOL_NAMES_EXEMPT_FROM_COLLAPSE,
): readonly Content[] {
  const options =
    maxBytesOrOptions !== null && typeof maxBytesOrOptions === 'object'
      ? maxBytesOrOptions
      : { maxBytesPerOldResponse: maxBytesOrOptions };
  const {
    maxBytesPerOldResponse = COLLAPSED_FUNCTION_RESPONSE_MAX_BYTES,
    segmenter: graphemeSegmenter = segmenter,
    protectedTurns: turnsToProtect = protectedTurns,
    exemptTools: retrievalTools = exemptTools,
    minReclaimableBytes = 0,
  } = options;

  // Find all indices of user messages that contain functionResponse
  const toolIndices: number[] = [];
  for (let i = 0; i < history.length; i++) {
    if (
      history[i].role === 'user' &&
      history[i].parts?.some((p) => !!p.functionResponse)
    ) {
      toolIndices.push(i);
    }
  }

  if (toolIndices.length <= turnsToProtect) {
    return history;
  }

  // The last N tool indices represent recent tool turns that must be protected.
  // Only prior tool indices are older completed turns eligible for collapsing.
  const cutoffToolIndex =
    toolIndices[toolIndices.length - turnsToProtect] ?? history.length;

  // Prioritize preserving the most recent older retrieval tool turns up to MAX_EXEMPT_RETRIEVAL_HISTORY_BYTES.
  let remainingExemptBytes = MAX_EXEMPT_RETRIEVAL_HISTORY_BYTES;
  const preservedExemptTurns = new Set<number>();
  for (let i = cutoffToolIndex - 1; i >= 0; i--) {
    if (remainingExemptBytes <= 0) {
      break;
    }
    const turn = history[i];
    if (turn.role !== 'user' || !turn.parts) {
      continue;
    }
    const hasExemptPart = turn.parts.some(
      (p) =>
        p.functionResponse &&
        isExemptRetrievalTool(p.functionResponse.name, retrievalTools),
    );
    if (!hasExemptPart) {
      continue;
    }
    const turnBytes = calculateHistoryByteSize([turn]);
    if (turnBytes <= remainingExemptBytes) {
      preservedExemptTurns.add(i);
      remainingExemptBytes -= turnBytes;
    } else {
      remainingExemptBytes = 0;
      break;
    }
  }

  let bytesReclaimed = 0;
  const collapseString = (str: string): string => {
    const totalBytes = Buffer.byteLength(str, 'utf8');
    if (totalBytes <= maxBytesPerOldResponse) {
      return str;
    }

    // Older versions appended the marker after filling the preview budget.
    const markerMatch = COLLAPSED_OUTPUT_MARKER_REGEX.exec(str);
    if (
      markerMatch &&
      Number(markerMatch[1]) > 0 &&
      Buffer.byteLength(str.slice(0, markerMatch.index), 'utf8') <=
        maxBytesPerOldResponse
    ) {
      return str;
    }

    const maxMarkerBytes = Buffer.byteLength(
      formatCollapsedOutputMarker(totalBytes),
      'utf8',
    );
    const previewBytes = Math.max(0, maxBytesPerOldResponse - maxMarkerBytes);
    let preview = '';
    let currentBytes = 0;

    if (previewBytes > 0) {
      for (const { segment } of graphemeSegmenter.segment(str)) {
        const segmentBytes = Buffer.byteLength(segment, 'utf8');
        if (currentBytes + segmentBytes > previewBytes) {
          break;
        }
        preview += segment;
        currentBytes += segmentBytes;
      }
    }

    const omittedBytes = totalBytes - currentBytes;
    const collapsed = preview + formatCollapsedOutputMarker(omittedBytes);
    if (Buffer.byteLength(collapsed, 'utf8') >= totalBytes) {
      return str;
    }
    return collapsed;
  };

  const collapseValue = (val: unknown): unknown => {
    if (typeof val === 'string') {
      return collapseString(val);
    }

    if (Array.isArray(val)) {
      let arrayModified = false;
      const newVal = val.map((item) => {
        const collapsed = collapseValue(item);
        if (collapsed !== item) {
          arrayModified = true;
        }
        return collapsed;
      });
      return arrayModified ? newVal : val;
    }

    if (typeof val === 'object' && val !== null) {
      const proto: unknown = Object.getPrototypeOf(val);
      if (proto !== Object.prototype && proto !== null) {
        return val;
      }

      let objModified = false;
      const copy: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(val)) {
        const collapsed = collapseValue(v);
        if (collapsed !== v) {
          objModified = true;
        }
        copy[k] = collapsed;
      }
      return objModified ? copy : val;
    }

    return val;
  };

  let modified = false;
  const newHistory = history.map((content, idx) => {
    // Only process older tool response turns before the protected recent window
    if (idx >= cutoffToolIndex || content.role !== 'user' || !content.parts) {
      return content;
    }

    let partsModified = false;
    const newParts = content.parts.map((part) => {
      if (part.inlineData) {
        partsModified = true;
        return {
          text: OMITTED_BINARY_MESSAGE,
        };
      }

      if (!part.functionResponse) {
        return part;
      }

      const hasNestedParts = Boolean(part.functionResponse.parts?.length);

      // Exempt retrieval and file reading tools from text collapsing while within the exempt byte budget,
      // but still strip any nested multimodal inlineData parts from older turns.
      if (
        isExemptRetrievalTool(part.functionResponse.name, retrievalTools) &&
        preservedExemptTurns.has(idx)
      ) {
        if (hasNestedParts) {
          partsModified = true;
          const { parts: _parts, ...cleanFunctionResponse } =
            part.functionResponse;
          return {
            ...part,
            functionResponse: cleanFunctionResponse,
          };
        }
        return part;
      }

      const resp: unknown = part.functionResponse.response;
      const newResp = resp !== undefined ? collapseValue(resp) : resp;

      if (newResp !== resp || hasNestedParts) {
        partsModified = true;
        const { parts: _parts, ...cleanFunctionResponse } =
          part.functionResponse;
        return {
          ...part,
          functionResponse:
            newResp !== undefined
              ? {
                  ...cleanFunctionResponse,
                  // eslint-disable-next-line @typescript-eslint/no-unsafe-type-assertion
                  response: newResp as Record<string, unknown>,
                }
              : cleanFunctionResponse,
        };
      }

      return part;
    });

    if (partsModified) {
      modified = true;
      const updatedTurn = { ...content, parts: newParts };
      if (minReclaimableBytes > 0) {
        bytesReclaimed +=
          calculateHistoryByteSize([content]) -
          calculateHistoryByteSize([updatedTurn]);
      }
      return updatedTurn;
    }
    return content;
  });

  return !modified || bytesReclaimed < minReclaimableBytes
    ? history
    : newHistory;
}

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
    case BASE_GEMINI_FLASH_MODEL:
    case LATEST_GEMINI_FLASH_MODEL:
    case LEGACY_CCPA_FLASH_MODEL:
      return 'chat-compression-3-flash';
    case PREVIEW_GEMINI_FLASH_LITE_MODEL:
    // fallthrough
    case BASE_GEMINI_FLASH_LITE_MODEL:
    case DEFAULT_GEMINI_FLASH_LITE_MODEL:
    case LATEST_GEMINI_FLASH_LITE_MODEL:
      return 'chat-compression-3.1-flash-lite';
    case 'gemini-2.5-flash-lite':
      return 'chat-compression-2.5-flash-lite';
    case DEFAULT_GEMINI_MODEL:
      return 'chat-compression-2.5-pro';
    case 'gemini-2.5-flash':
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

          contentStr = contentStr ?? '';
          const nestedParts: Part[] = part.functionResponse.parts ?? [];
          if (!contentStr && nestedParts.length > 0) {
            contentStr =
              nestedParts
                .map(
                  (p) =>
                    p.text ||
                    (p.inlineData
                      ? `[Inline Data: ${p.inlineData.mimeType}]`
                      : ''),
                )
                .filter(Boolean)
                .join('\n') || JSON.stringify(nestedParts, null, 2);
          }
          const nestedTokens =
            nestedParts.length > 0 ? estimateTokenCountSync(nestedParts) : 0;
          const textTokens = estimateTokenCountSync([{ text: contentStr }]);
          const tokens = textTokens + nestedTokens;

          if (
            functionResponseTokenCounter + tokens >
            COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET
          ) {
            const toolName =
              part.functionResponse.name?.trim() || 'generic_tool';
            if (
              part.functionResponse.response !== undefined &&
              nestedParts.length > 0 &&
              functionResponseTokenCounter + textTokens <=
                COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET
            ) {
              newParts.unshift({
                functionResponse: {
                  id: part.functionResponse.id,
                  name: toolName,
                  response: part.functionResponse.response,
                },
              });
              functionResponseTokenCounter += textTokens;
            } else {
              try {
                // Budget exceeded: Truncate this response.
                const { outputFile } = await saveTruncatedToolOutput(
                  contentStr,
                  toolName,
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
                    id: part.functionResponse.id,
                    name: toolName,
                    response: { output: truncatedMessage },
                  },
                });

                // Count the small truncated placeholder towards the budget.
                functionResponseTokenCounter += estimateTokenCountSync([
                  { text: truncatedMessage },
                ]);
              } catch (error) {
                // Fallback: if truncation fails, keep the original part to avoid data loss in the chat.
                debugLogger.debug(
                  'Failed to truncate history to budget:',
                  error,
                );
                newParts.unshift(part);
                functionResponseTokenCounter += tokens;
              }
            }
          } else {
            // Within budget: keep the full response.
            functionResponseTokenCounter += tokens;
            newParts.unshift(part);
          }
        } else if (part.inlineData) {
          const tokens = estimateTokenCountSync([part]);
          if (
            functionResponseTokenCounter + tokens >
            COMPRESSION_FUNCTION_RESPONSE_TOKEN_BUDGET
          ) {
            const omittedPart: Part = {
              text: OMITTED_BINARY_MESSAGE,
            };
            newParts.unshift(omittedPart);
            functionResponseTokenCounter += estimateTokenCountSync([
              omittedPart,
            ]);
          } else {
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

    const lastPromptTokenCount = chat.getLastPromptTokenCount();
    const originalTokenCount =
      lastPromptTokenCount > 0
        ? lastPromptTokenCount
        : estimateTokenCountSync(curatedHistory.flatMap((c) => c.parts || []));

    // Don't compress if not forced and we are under the limit.
    let autoCompressionThresholdTokens: number | undefined;
    if (!force) {
      const threshold =
        (await config.getCompressionThreshold()) ??
        DEFAULT_COMPRESSION_TOKEN_THRESHOLD;
      autoCompressionThresholdTokens = threshold * tokenLimit(model);
      const isOverModelThreshold =
        originalTokenCount >= autoCompressionThresholdTokens;

      if (!isOverModelThreshold) {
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
      let summaryResponse;
      try {
        summaryResponse = await config.getBaseLlmClient().generateContent({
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
      } catch (error) {
        if (abortSignal?.aborted) {
          throw error;
        }
        debugLogger.warn(
          'Compression summarizer failed; continuing without compression.',
          error,
        );
        logChatCompression(
          config,
          makeChatCompressionEvent({
            tokens_before: originalTokenCount,
            tokens_after: originalTokenCount,
          }),
        );
        return {
          newHistory: null,
          info: {
            originalTokenCount,
            newTokenCount: originalTokenCount,
            compressionStatus:
              CompressionStatus.COMPRESSION_FAILED_EMPTY_SUMMARY,
          },
        };
      }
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

      if (
        newTokenCount >= originalTokenCount ||
        (!force &&
          autoCompressionThresholdTokens !== undefined &&
          newTokenCount >= autoCompressionThresholdTokens &&
          hasKnownLimit &&
          projectedTokenCount >= limit)
      ) {
        // This budget did not reduce the history enough; a more aggressive one
        // may still help.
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
    } else {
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
}
