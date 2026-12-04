#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$PROJECT_ROOT"
export KAGGLE_CONFIG_DIR="$PROJECT_ROOT/.kaggle"
export XDG_CONFIG_HOME="$PROJECT_ROOT/.config"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$KAGGLE_CONFIG_DIR" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
if [[ ! -x "$PROJECT_ROOT/.venv/bin/kaggle" ]]; then
    echo "Kaggle CLI is missing from the project .venv." >&2
    exit 127
fi
exec "$PROJECT_ROOT/.venv/bin/python" "$PROJECT_ROOT/scripts/kaggle_entrypoint.py" "$@"
