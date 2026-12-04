#!/usr/bin/env python3
"""Configure project-local GitHub authentication without printing the token."""

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
OWNER = "wgyhm"
REPOSITORY = "wgyhm/CVPJ2026"


def token_path():
    path = ROOT / ".config/github/token"
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("GitHub credentials must stay inside this project")
    return path


def get_token():
    value = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not value:
        path = token_path()
        value = path.read_text().strip() if path.is_file() else ""
    if not value:
        raise ValueError("Run python3 scripts/github_auth.py login in your terminal first")
    return value


def api(path, token):
    request = urllib.request.Request("https://api.github.com/" + path, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "CVPJ2026",
        "Authorization": "Bearer " + token,
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ValueError(f"GitHub returned HTTP {error.code} for {path}") from None
    except urllib.error.URLError:
        raise ValueError("Cannot reach GitHub API; check this process's network/proxy settings") from None


def account(token):
    user = api("user", token)
    if user["login"].lower() != OWNER:
        raise ValueError(f"Expected account {OWNER}, authenticated as {user['login']}")
    return user


def status(token):
    user = account(token)
    print(f"Authenticated account: {user['login']}")
    repository = api("repos/" + REPOSITORY, token)
    if repository["full_name"].lower() != REPOSITORY.lower():
        raise ValueError("Unexpected repository returned by GitHub")
    print(json.dumps({"repository": repository["full_name"], "private": repository["private"],
                      "default_branch": repository["default_branch"],
                      "account_push_permission": repository.get("permissions", {}).get("push")}, indent=2))


def main():
    # Git invokes GIT_ASKPASS with the prompt as one argument. Output is consumed
    # by Git; the token is never part of a command line or repository URL.
    if len(sys.argv) == 2 and sys.argv[1].startswith(("Username for '", "Password for '")):
        prompt = sys.argv[1]
        address = urlsplit(prompt.split("'", 2)[1])
        if address.scheme != "https" or address.hostname != "github.com" or address.port not in (None, 443):
            raise ValueError("Credentials are restricted to https://github.com")
        if prompt.startswith("Username"):
            print(OWNER)
        elif address.username == OWNER:
            print(get_token())
        else:
            raise ValueError("Unexpected GitHub username in password prompt")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("login", "status"))
    args = parser.parse_args()
    if args.command == "status":
        status(get_token())
        return
    if not sys.stdin.isatty():
        raise ValueError("Login requires your interactive terminal; do not pass a token as an argument")
    token = getpass.getpass("GitHub fine-grained token (hidden): ").strip()
    account(token)
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        temporary.write(token + "\n")
        saved = Path(temporary.name)
    try:
        os.chmod(saved, 0o600)
        saved.replace(path)
    finally:
        saved.unlink(missing_ok=True)
    print("Saved credentials to ignored project-local .config/github/token (mode 600).")
    status(token)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
