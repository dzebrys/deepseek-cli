/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { GEMINI_DIR, homedir } from './paths.js';
import { debugLogger } from './debugLogger.js';

/** The directory Gemini CLI uses. deepseek-cli reads it once, then leaves it. */
const LEGACY_DIR = '.gemini';

// Skip transient state. `tmp` is a rebuildable cache and can be large.
// `worktrees` holds real git worktrees and must never be copied.
const SKIPPED_ENTRIES = new Set(['tmp', 'worktrees']);

/**
 * Copies a legacy config directory to its deepseek-cli location, once.
 *
 * The copy runs only when the new directory is absent and the legacy directory
 * exists. It never deletes the legacy directory, so the Gemini CLI keeps every
 * file it owns.
 */
function copyLegacyDir(legacyDir: string, newDir: string): void {
  if (path.resolve(legacyDir) === path.resolve(newDir)) {
    return;
  }
  if (fs.existsSync(newDir) || !fs.existsSync(legacyDir)) {
    return;
  }

  try {
    fs.cpSync(legacyDir, newDir, {
      recursive: true,
      filter: (src) => !SKIPPED_ENTRIES.has(path.basename(src)),
    });
    debugLogger.debug(`Migrated config dir ${legacyDir} -> ${newDir}`);
  } catch (e) {
    debugLogger.warn(
      `Config dir migration failed: ${e instanceof Error ? e.message : String(e)}`,
    );
  }
}

/**
 * Moves the global config directory from `~/.gemini` to `~/.deepseek` on first
 * use. `homedir()` resolves the home override, so the copy follows
 * `DEEPSEEK_CLI_HOME` and `GEMINI_CLI_HOME`.
 */
export function migrateGlobalConfigDir(): void {
  copyLegacyDir(
    path.join(homedir(), LEGACY_DIR),
    path.join(homedir(), GEMINI_DIR),
  );
}

/**
 * Moves a project config directory from `<project>/.gemini` to
 * `<project>/.deepseek` on first use.
 */
export function migrateProjectConfigDir(projectRoot: string): void {
  copyLegacyDir(
    path.join(projectRoot, LEGACY_DIR),
    path.join(projectRoot, GEMINI_DIR),
  );
}
