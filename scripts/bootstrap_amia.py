#!/usr/bin/env python3
"""Initialize metadata and manifests from the pinned official AMIA ZIP.

Does not download data, extract images, start training, or submit predictions.
The compatibility file amia-official-files.json is derived from this locally
verified ZIP; it is not claimed to be an independently fetched remote listing.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

from amia_data import META, ROOT, SLUG, local


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize(archive, config, manifests, metadata_dir):
    archive, manifests, metadata_dir = map(local, (archive, manifests, metadata_dir))
    reference = config["dataset"]
    if sha256_file(archive) != reference["archive_sha256"]:
        raise ValueError("ZIP differs from the pinned project snapshot; inspect before updating its reference")
    with zipfile.ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        expected_names = set(reference["metadata"])
        metadata = {}
        names = [member.filename for member in members]
        if len(set(names)) != len(names) or len(names) != reference["file_count"]:
            raise ValueError("Unexpected ZIP member count or duplicate name")
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Unsafe archive member")
        if {name for name in names if not name.endswith(".png")} != expected_names:
            raise ValueError("Unexpected metadata names")
        for name, expected in reference["metadata"].items():
            content = source.read(name)
            if hashlib.sha256(content).hexdigest() != expected["sha256"]:
                raise ValueError(f"Metadata hash mismatch: {name}")
            target = local(metadata_dir / name)
            if target.exists() and target.read_bytes() != content:
                raise ValueError(f"Refusing to replace different local metadata: {name}")
            metadata[name] = {"sha256": expected["sha256"]}
        listing = {"files": [{"name": item.filename, "bytes": item.file_size} for item in members],
                   "summary": {"complete": True},
                   "provenance": "Local ZIP central directory after pinned archive SHA-256 verification",
                   "archive_sha256": reference["archive_sha256"]}
        manifests.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        for name in metadata:
            target = local(metadata_dir / name)
            if not target.exists():
                target.write_bytes(source.read(name))
        for filename, value in (("amia-official-files.json", listing),
                                ("metadata-inspection.json", metadata),
                                ("preparation_status.json", {"state": "archive_ready", "downloaded_images": 0})):
            target = local(manifests / filename)
            # Preserve detailed original manifests and completed preparation state.
            if not target.exists():
                target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def verify_splits(config):
    for name, reference in config["splits"].items():
        path = local(ROOT / reference["path"])
        if sha256_file(path) != reference["sha256"]:
            raise ValueError(f"Fixed split differs from the reference: {name}")
        print(f"Verified seed42 {name}: {reference['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-splits", action="store_true", help="Only compare existing ID files to pinned hashes")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/reproducibility.json").read_text())
    if args.verify_splits:
        verify_splits(config)
    else:
        initialize(ROOT / "data/raw" / SLUG / f"{SLUG}.zip", config, ROOT / "data/manifests", META)
        print("Metadata and manifests ready. Next: validate_amia_archive.py, then split_amia.py")


if __name__ == "__main__":
    main()
