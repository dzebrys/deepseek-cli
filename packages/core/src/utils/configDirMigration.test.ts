/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import {
  isProjectConfigMigrationEnabled,
  migrateGlobalConfigDir,
  migrateProjectConfigDir,
} from './configDirMigration.js';

const ENV_KEYS = [
  'DEEPSEEK_CLI_HOME',
  'GEMINI_CLI_HOME',
  'DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG',
  'GEMINI_CLI_MIGRATE_PROJECT_CONFIG',
];

describe('configDirMigration', () => {
  let tmpDir: string;
  let savedEnv: Record<string, string | undefined>;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-migration-'));
    savedEnv = {};
    for (const key of ENV_KEYS) {
      savedEnv[key] = process.env[key];
      delete process.env[key];
    }
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
    for (const key of ENV_KEYS) {
      if (savedEnv[key] === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = savedEnv[key];
      }
    }
  });

  function writeFile(dir: string, name: string, content: string): void {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, name), content);
  }

  describe('isProjectConfigMigrationEnabled', () => {
    it('is off when no variable is set', () => {
      expect(isProjectConfigMigrationEnabled()).toBe(false);
    });

    it.each(['1', 'true', 'TRUE', 'yes'])('is on for %s', (value) => {
      process.env['DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG'] = value;
      expect(isProjectConfigMigrationEnabled()).toBe(true);
    });

    it('is off for other values', () => {
      process.env['DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG'] = '0';
      expect(isProjectConfigMigrationEnabled()).toBe(false);
    });

    it('accepts the legacy Gemini CLI variable name', () => {
      process.env['GEMINI_CLI_MIGRATE_PROJECT_CONFIG'] = '1';
      expect(isProjectConfigMigrationEnabled()).toBe(true);
    });
  });

  describe('migrateGlobalConfigDir', () => {
    it('copies ~/.gemini into ~/.deepseek and keeps the legacy files', () => {
      const home = path.join(tmpDir, 'home');
      process.env['DEEPSEEK_CLI_HOME'] = home;
      writeFile(path.join(home, '.gemini'), 'settings.json', '{"a":1}');

      migrateGlobalConfigDir();

      expect(
        fs.readFileSync(path.join(home, '.deepseek', 'settings.json'), 'utf-8'),
      ).toBe('{"a":1}');
      expect(fs.existsSync(path.join(home, '.gemini', 'settings.json'))).toBe(
        true,
      );
    });

    it('skips tmp and worktrees', () => {
      const home = path.join(tmpDir, 'home');
      process.env['DEEPSEEK_CLI_HOME'] = home;
      writeFile(path.join(home, '.gemini'), 'settings.json', '{}');
      writeFile(path.join(home, '.gemini', 'tmp'), 'cache.bin', 'x');
      writeFile(path.join(home, '.gemini', 'worktrees'), 'w', 'x');

      migrateGlobalConfigDir();

      expect(fs.existsSync(path.join(home, '.deepseek', 'settings.json'))).toBe(
        true,
      );
      expect(fs.existsSync(path.join(home, '.deepseek', 'tmp'))).toBe(false);
      expect(fs.existsSync(path.join(home, '.deepseek', 'worktrees'))).toBe(
        false,
      );
    });

    it('does not overwrite an existing ~/.deepseek', () => {
      const home = path.join(tmpDir, 'home');
      process.env['DEEPSEEK_CLI_HOME'] = home;
      writeFile(path.join(home, '.gemini'), 'settings.json', '{"old":true}');
      writeFile(path.join(home, '.deepseek'), 'settings.json', '{"new":true}');

      migrateGlobalConfigDir();

      expect(
        fs.readFileSync(path.join(home, '.deepseek', 'settings.json'), 'utf-8'),
      ).toBe('{"new":true}');
    });
  });

  describe('migrateProjectConfigDir', () => {
    it('does nothing by default', () => {
      const project = path.join(tmpDir, 'project');
      writeFile(path.join(project, '.gemini'), 'settings.json', '{}');

      migrateProjectConfigDir(project);

      expect(fs.existsSync(path.join(project, '.deepseek'))).toBe(false);
    });

    it('copies when the user opts in', () => {
      const project = path.join(tmpDir, 'project');
      process.env['DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG'] = '1';
      writeFile(path.join(project, '.gemini'), 'settings.json', '{"p":1}');

      migrateProjectConfigDir(project);

      expect(
        fs.readFileSync(
          path.join(project, '.deepseek', 'settings.json'),
          'utf-8',
        ),
      ).toBe('{"p":1}');
    });

    it('never copies into a home directory, even when opted in', () => {
      const home = path.join(tmpDir, 'home');
      process.env['DEEPSEEK_CLI_HOME'] = home;
      process.env['DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG'] = '1';
      writeFile(path.join(home, '.gemini'), 'settings.json', '{}');

      migrateProjectConfigDir(home);

      expect(fs.existsSync(path.join(home, '.deepseek'))).toBe(false);
    });

    it('does not overwrite an existing project .deepseek', () => {
      const project = path.join(tmpDir, 'project');
      process.env['DEEPSEEK_CLI_MIGRATE_PROJECT_CONFIG'] = '1';
      writeFile(path.join(project, '.gemini'), 'settings.json', '{"old":true}');
      writeFile(
        path.join(project, '.deepseek'),
        'settings.json',
        '{"new":true}',
      );

      migrateProjectConfigDir(project);

      expect(
        fs.readFileSync(
          path.join(project, '.deepseek', 'settings.json'),
          'utf-8',
        ),
      ).toBe('{"new":true}');
    });
  });
});
