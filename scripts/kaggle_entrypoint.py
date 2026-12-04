"""Keep Kaggle SDK 0.1.38 credential paths inside the project.

This SDK still expands literal ~/.kaggle paths for tokens and OAuth even
when KAGGLE_CONFIG_DIR is set. Redirect only that prefix in this CLI process;
the shared environment and installed dependencies remain unchanged.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / ".kaggle"
if CONFIG_DIR.resolve() != CONFIG_DIR:
    raise SystemExit("Kaggle config directory must stay inside the project")
os.environ["KAGGLE_CONFIG_DIR"] = str(CONFIG_DIR)
_original_expanduser = os.path.expanduser


def _project_expanduser(path):
    value = os.fspath(path)
    if isinstance(value, str) and (
        value == "~/.kaggle" or value.startswith("~/.kaggle/")
    ):
        return str(CONFIG_DIR) + value[len("~/.kaggle"):]
    return _original_expanduser(value)


os.path.expanduser = _project_expanduser

if __name__ == "__main__":
    sys.argv[0] = str(PROJECT_ROOT / ".venv/bin/kaggle")
    from kaggle.cli import main

    sys.exit(main())
