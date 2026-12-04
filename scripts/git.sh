#!/usr/bin/env bash
# Keep Git configuration and GitHub authentication scoped to this checkout.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$PROJECT_ROOT"
export GIT_CONFIG_NOSYSTEM=1
export GIT_CONFIG_GLOBAL=/dev/null
export GIT_CEILING_DIRECTORIES="$PROJECT_ROOT"
export GIT_TERMINAL_PROMPT=0
export GIT_ASKPASS="$PROJECT_ROOT/scripts/github_auth.py"
export PYTHONDONTWRITEBYTECODE=1
exec git -c credential.helper= "$@"
