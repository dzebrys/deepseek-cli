/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Environment variables that deepseek-cli reads.
 *
 * Each entry lists the deepseek-cli name first and the legacy Gemini CLI name
 * second. deepseek-cli reads the first name that is set, so a user who already
 * exports a Gemini CLI name keeps working. The legacy names disappear in a
 * later release.
 */
export const ENV_VARS = {
  home: ['DEEPSEEK_CLI_HOME', 'GEMINI_CLI_HOME'],
  configDir: ['DEEPSEEK_CONFIG_DIR', 'GEMINI_CONFIG_DIR'],
  systemSettings: [
    'DEEPSEEK_CLI_SYSTEM_SETTINGS_PATH',
    'GEMINI_CLI_SYSTEM_SETTINGS_PATH',
  ],
  systemDefaults: [
    'DEEPSEEK_CLI_SYSTEM_DEFAULTS_PATH',
    'GEMINI_CLI_SYSTEM_DEFAULTS_PATH',
  ],
  trustedFolders: [
    'DEEPSEEK_CLI_TRUSTED_FOLDERS_PATH',
    'GEMINI_CLI_TRUSTED_FOLDERS_PATH',
  ],
  ideServerPort: ['DEEPSEEK_CLI_IDE_SERVER_PORT', 'GEMINI_CLI_IDE_SERVER_PORT'],
  noRelaunch: ['DEEPSEEK_CLI_NO_RELAUNCH', 'GEMINI_CLI_NO_RELAUNCH'],
  migrateProjectConfig: [
    'DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG',
    'GEMINI_CLI_MIGRATE_PROJECT_CONFIG',
  ],
} as const;

/**
 * Reads the deepseek-cli variable first, then the legacy Gemini CLI variable.
 * Returns undefined when neither name is set.
 */
export function readEnv(name: keyof typeof ENV_VARS): string | undefined {
  const [current, legacy] = ENV_VARS[name];
  return process.env[current] ?? process.env[legacy];
}
