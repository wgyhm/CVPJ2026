#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODEX_LAUNCHER="$PROJECT_DIR/../codex/start.sh"

if [[ ! -f "$CODEX_LAUNCHER" || ! -r "$CODEX_LAUNCHER" ]]; then
    printf 'Cannot read the existing Codex launcher: %s\n' "$CODEX_LAUNCHER" >&2
    exit 1
fi

# Keep the existing authentication, environment and proxy lifecycle management.
# Starting here also makes the project AGENTS.md available to Codex.
cd -- "$PROJECT_DIR"
exec bash "$CODEX_LAUNCHER" "$@"
