/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect } from 'vitest';
import { getCompressionPrompt } from './snippets.js';
import { getCompressionPrompt as getLegacyCompressionPrompt } from './snippets.legacy.js';

/**
 * Both prompt variants must preserve the user's own words and the record of
 * errors that were already fixed. A resumed session that forgets either one
 * repeats solved work or contradicts an instruction the user gave.
 */
const variants = [
  { name: 'modern', render: () => getCompressionPrompt() },
  { name: 'legacy', render: () => getLegacyCompressionPrompt() },
];

describe.each(variants)('compression prompt ($name)', ({ render }) => {
  it('records user messages verbatim', () => {
    const prompt = render();

    expect(prompt).toContain('<user_messages>');
    expect(prompt).toContain(
      'Every user message that is not a tool result, in order, quoted verbatim',
    );
    expect(prompt).toContain('Never paraphrase an instruction');
  });

  it('records errors and their fixes', () => {
    const prompt = render();

    expect(prompt).toContain('<errors_and_fixes>');
    expect(prompt).toContain(
      'what failed, the cause, the fix, and any user feedback that changed the approach',
    );
    expect(prompt).toContain('Mark an error that is still unresolved as OPEN');
  });

  it('keeps the decisions rule next to the user message rule', () => {
    const prompt = render();

    const decisionsRule = prompt.indexOf(
      'Never list a question that has an answer as open',
    );
    const userMessagesRule = prompt.indexOf(
      "The user's own words carry intent that no paraphrase keeps",
    );

    expect(decisionsRule).toBeGreaterThan(-1);
    expect(userMessagesRule).toBeGreaterThan(decisionsRule);
  });

  it('places the new sections inside the snapshot schema', () => {
    const prompt = render();

    // The prose rule names the tags too, so measure inside the schema only.
    const schemaStart = prompt.indexOf('The structure MUST be as follows:');
    expect(schemaStart).toBeGreaterThan(-1);
    const schema = prompt.slice(schemaStart);

    const decisionsEnd = schema.indexOf('</decisions>');
    const userMessagesStart = schema.indexOf('<user_messages>');
    const knowledgeStart = schema.indexOf('<key_knowledge>');
    const knowledgeEnd = schema.indexOf('</key_knowledge>');
    const errorsStart = schema.indexOf('<errors_and_fixes>');
    const artifactStart = schema.indexOf('<artifact_trail>');

    expect(decisionsEnd).toBeGreaterThan(-1);
    expect(userMessagesStart).toBeGreaterThan(decisionsEnd);
    expect(knowledgeStart).toBeGreaterThan(userMessagesStart);
    expect(errorsStart).toBeGreaterThan(knowledgeEnd);
    expect(artifactStart).toBeGreaterThan(errorsStart);
  });
});
