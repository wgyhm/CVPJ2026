#!/usr/bin/env python3
"""Fetch pinned COCO initialization weights, or verify existing local files."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from amia_data import ROOT, local


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files without downloading")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/reproducibility.json").read_text())
    for slug, record in config["weights"].items():
        target = local(ROOT / record["path"])
        if target.is_file():
            if sha256_file(target) != record["sha256"]:
                raise ValueError(f"Existing checkpoint has a different SHA-256: {target}")
        elif args.check:
            raise FileNotFoundError(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = local(target.with_suffix(".pt.download-part"))
            request = urllib.request.Request(record["url"], headers={"User-Agent": "CVPJ2026"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                if sha256_file(temporary) != record["sha256"]:
                    raise ValueError(f"Downloaded checkpoint SHA-256 mismatch: {slug}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Verified {slug}: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
