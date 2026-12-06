#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CODEX_LAUNCHER="$PROJECT_DIR/../codex/start.sh"

if [ ! -f "$CODEX_LAUNCHER" ] || [ ! -r "$CODEX_LAUNCHER" ]; then
    printf 'Cannot read the existing Codex launcher: %s\n' "$CODEX_LAUNCHER" >&2
    exit 1
fi

if [ ! -x "$CODEX_LAUNCHER" ]; then
    printf 'Codex launcher is not executable: %s\n' "$CODEX_LAUNCHER" >&2
    exit 1
fi

# Let the shared launcher's shebang choose its runtime and bootstrap chain.
# Keep this repository as the working directory and forward arguments unchanged.
cd -- "$PROJECT_DIR"
exec "$CODEX_LAUNCHER" "$@"
