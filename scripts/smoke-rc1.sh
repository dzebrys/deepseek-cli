#!/usr/bin/env bash
#
# Smoke-test the locally built bundle without touching the real ~/.deepseek.
#
# Usage:
#   scripts/smoke-rc1.sh smoke
#   scripts/smoke-rc1.sh interactive [CLI args...]
#   scripts/smoke-rc1.sh tests
#   scripts/smoke-rc1.sh clean
#
# Environment overrides (must stay under /tmp):
#   DEEPSEEK_SMOKE_HOME=/tmp/deepseek-rc1-home
#   DEEPSEEK_SMOKE_WORK=/tmp/deepseek-rc1-work

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="$ROOT/bundle/deepseek.js"
TEST_HOME="${DEEPSEEK_SMOKE_HOME:-/tmp/deepseek-rc1-home}"
TEST_WORK="${DEEPSEEK_SMOKE_WORK:-/tmp/deepseek-rc1-work}"

usage() {
  cat <<EOF
Usage: $(basename "$0") <command>

Commands:
  smoke                 Check bundle version and help in an isolated home.
  interactive [args]    Launch the bundle in the isolated workspace.
  tests                 Run targeted core unit tests for the Tier 1 fixes.
  clean                 Remove the isolated home and workspace under /tmp.

Isolated paths:
  home: $TEST_HOME
  work: $TEST_WORK

For interactive testing, set DEEPSEEK_API_KEY in this terminal first.
EOF
}

require_tmp_path() {
  local value="$1"
  local label="$2"
  case "$value" in
    /tmp/*)
      return 0
      ;;
    *)
      printf 'Refusing %s path outside /tmp: %s\n' "$label" "$value" >&2
      exit 1
      ;;
  esac
}

require_bundle() {
  if [[ ! -f "$BUNDLE" ]]; then
    printf 'Bundle not found: %s\nRun "npm run bundle" first.\n' "$BUNDLE" >&2
    exit 1
  fi
}

ensure_dirs() {
  require_tmp_path "$TEST_HOME" "home"
  require_tmp_path "$TEST_WORK" "work"
  mkdir -p "$TEST_HOME" "$TEST_WORK"
}

clean_dirs() {
  local dir
  for dir in "$TEST_HOME" "$TEST_WORK"; do
    require_tmp_path "$dir" "cleanup"
    rm -rf -- "$dir"
  done
  printf 'Removed %s and %s\n' "$TEST_HOME" "$TEST_WORK"
}

run_smoke() {
  require_bundle
  ensure_dirs

  printf 'Bundle: %s\n' "$BUNDLE"
  printf 'Isolated home: %s\n' "$TEST_HOME"
  printf 'Isolated work: %s\n' "$TEST_WORK"

  DEEPSEEK_CLI_HOME="$TEST_HOME" node "$BUNDLE" --version
  DEEPSEEK_CLI_HOME="$TEST_HOME" node "$BUNDLE" --help >/dev/null

  printf 'Smoke checks passed.\n'
  printf 'Launch interactive test with:\n'
  printf '  %s interactive\n' "$0"
}

run_interactive() {
  require_bundle
  ensure_dirs

  if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    printf 'Warning: DEEPSEEK_API_KEY is not set. Interactive requests may fail.\n' >&2
  fi

  printf 'Launching in %s with home %s\n' "$TEST_WORK" "$TEST_HOME"
  cd "$TEST_WORK"
  DEEPSEEK_CLI_HOME="$TEST_HOME" node "$BUNDLE" --skip-trust "$@"
}

run_tests() {
  cd "$ROOT"
  npm test -w @google/gemini-cli-core -- \
    src/routing/strategies/approvalModeStrategy.test.ts \
    src/context/chatCompressionService.test.ts \
    src/core/client.test.ts \
    src/services/chatRecordingService.test.ts \
    src/tools/write-file.test.ts \
    src/tools/line-endings.test.ts \
    src/tools/shell.test.ts \
    src/utils/messageInspectors.test.ts \
    src/utils/shell-utils.test.ts \
    src/hooks/hookRunner.test.ts \
    src/policy/policy-engine.test.ts \
    src/utils/envExpansion.test.ts
}

command="${1:-smoke}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$command" in
  smoke)
    run_smoke
    ;;
  interactive|--interactive)
    run_interactive "$@"
    ;;
  tests|--tests)
    run_tests
    ;;
  clean|--clean)
    clean_dirs
    ;;
  -h|--help)
    usage
    ;;
  *)
    printf 'Unknown command: %s\n' "$command" >&2
    usage >&2
    exit 2
    ;;
esac
