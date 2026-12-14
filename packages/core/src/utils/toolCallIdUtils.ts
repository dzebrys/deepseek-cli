/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Returns the tool call id without the `<toolName>__` prefix.
 *
 * Tool call ids are prefixed with the tool name in history so that ACP
 * compliant IDEs can render the tool from the id. Providers expect the raw id
 * the API returned, so requests and persisted history normalize to this form.
 */
export function stripToolCallIdPrefix(
  id: string | undefined,
  name: string | undefined,
): string | undefined {
  if (!id) {
    return id;
  }
  const toolName = name?.trim() || 'generic_tool';
  const prefix = `${toolName}__`;
  return id.startsWith(prefix) ? id.substring(prefix.length) : id;
}
