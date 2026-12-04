"""Extract the official AMIA archive and verify every file and PNG.

Run with the project's .venv/bin/python from CVPJ. This never changes labels.
"""

import csv
import hashlib
import io
import json
import os
import stat
import threading
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASET = "amia-public-challenge-2026"
ARCHIVE = ROOT / "data/raw" / DATASET / f"{DATASET}.zip"
DESTINATION = ROOT / "data/extracted" / DATASET
MANIFESTS = ROOT / "data/manifests"


def local(path):
    path = Path(path)
    if not path.is_relative_to(ROOT) or path.resolve() != path:
        raise ValueError(f"Path must stay inside CVPJ without symlinks: {path}")
    return path


def dump_json(path, value):
    path = local(path)
    temporary = local(path.with_suffix(path.suffix + ".tmp"))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with local(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    os.chdir(ROOT)
    local(ARCHIVE)
    local(DESTINATION).mkdir(parents=True, exist_ok=True)
    listing = json.loads(local(MANIFESTS / "amia-official-files.json").read_text())
    expected = {item["name"]: item["bytes"] for item in listing["files"]}
    assert listing["summary"]["complete"] and len(expected) == 15004
    metadata = json.loads(local(MANIFESTS / "metadata-inspection.json").read_text())
    status_path = MANIFESTS / "preparation_status.json"
    status = json.loads(local(status_path).read_text())
    status.pop("error", None)
    status.pop("error_type", None)
    status.update(state="archive_verifying_and_extracting", archive_download_complete=True,
                  checked_at_utc=datetime.now(timezone.utc).isoformat())
    dump_json(status_path, status)

    with zipfile.ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        for member in members:
            parts = PurePosixPath(member.filename)
            if parts.is_absolute() or ".." in parts.parts:
                raise ValueError("Unexpected archive path")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Archive contains a symlink")
            local(DESTINATION / member.filename)
        files = [member for member in members if not member.is_dir()]
        names = [member.filename for member in files]
        assert len(names) == len(set(names)) == len(expected)
        assert set(names) == set(expected), "Archive and official file listing disagree"
        for member in files:
            assert member.file_size == expected[member.filename], member.filename

        thread_state = threading.local()
        worker_archives = []

        def initialize_reader():
            # Each worker owns a separate descriptor and ZIP reader. Sharing
            # one reader caused overlapping-entry errors on this filesystem.
            thread_state.archive = zipfile.ZipFile(ARCHIVE)
            worker_archives.append(thread_state.archive)

        def extract_and_check(member):
            # Reading the entire member also verifies its ZIP CRC.
            content = thread_state.archive.read(member.filename)
            assert len(content) == expected[member.filename]
            digest = hashlib.sha256(content).hexdigest()
            width = height = ""
            mode = pixel_digest = ""
            if member.filename.endswith(".png"):
                with Image.open(io.BytesIO(content)) as image:
                    assert image.format == "PNG"
                    assert image.size == (1024, 1024), member.filename
                    image.verify()
                with Image.open(io.BytesIO(content)) as image:
                    image.load()
                    width, height = image.size
                    mode = image.mode
                    pixels = hashlib.sha256(f"{mode}:{width}:{height}:".encode())
                    pixels.update(image.tobytes())
                    pixel_digest = pixels.hexdigest()
            else:
                assert member.filename in metadata
                assert digest == metadata[member.filename]["sha256"]
            target = local(DESTINATION / member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or sha256_file(target) != digest:
                temporary = local(target.with_name(target.name + ".extract-part"))
                temporary.write_bytes(content)
                temporary.replace(target)
            return {
                "remote_name": member.filename,
                "relative_path": str(target.relative_to(ROOT)),
                "expected_bytes": expected[member.filename],
                "actual_bytes": len(content),
                "crc32": f"{member.CRC:08x}",
                "actual_sha256": digest,
                "width": width, "height": height, "mode": mode,
                "pixel_sha256": pixel_digest,
                "status": "verified",
            }

        rows = []
        try:
            with ThreadPoolExecutor(max_workers=4, initializer=initialize_reader) as pool:
                for number, result in enumerate(pool.map(extract_and_check, files), 1):
                    rows.append(result)
                    if number % 500 == 0 or number == len(files):
                        print(json.dumps({"stage": "verify_extract", "verified_files": number,
                                          "total_files": len(files)}), flush=True)
        finally:
            for worker_archive in worker_archives:
                worker_archive.close()

    rows.sort(key=lambda row: row["remote_name"])
    by_pixels = defaultdict(list)
    modes = Counter()
    for row in rows:
        if row["pixel_sha256"]:
            by_pixels[row["pixel_sha256"]].append(row["remote_name"])
            modes[row["mode"]] += 1
    duplicate_groups = [names for names in by_pixels.values() if len(names) > 1]
    cross_official_groups = [names for names in duplicate_groups
                             if len({name.split("/", 1)[0] for name in names}) > 1]
    manifest_path = local(MANIFESTS / "amia-validated-files.csv")
    temporary = local(manifest_path.with_suffix(".csv.tmp"))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(manifest_path)
    print(json.dumps({"stage": "hash_archive", "bytes": ARCHIVE.stat().st_size}), flush=True)
    report = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "verified",
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_bytes": ARCHIVE.stat().st_size,
        "archive_sha256": sha256_file(ARCHIVE),
        "archive_crc_all_members_passed": True,
        "file_count": len(rows), "png_count": sum(modes.values()),
        "png_sizes": {"1024x1024": sum(modes.values())},
        "png_modes": dict(modes),
        "total_uncompressed_bytes": sum(row["actual_bytes"] for row in rows),
        "original_metadata_hashes_match": True,
        "decoded_pixel_duplicate_groups": duplicate_groups,
        "cross_official_train_test_pixel_duplicate_groups": cross_official_groups,
        "pixel_duplicate_scope": "Identical decoded pixels, mode and dimensions; patient identity is not available",
        "file_manifest": str(manifest_path.relative_to(ROOT)),
    }
    assert report["file_count"] == 15004 and report["png_count"] == 15000
    dump_json(MANIFESTS / "amia-data-validation.json", report)
    status.update(state="images_verified_split_pending", downloaded_images=15000,
                  image_download_started=True, archive_download_complete=True,
                  validated_images=15000, image_validation_report="data/manifests/amia-data-validation.json")
    dump_json(status_path, status)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"decoded_pixel_duplicate_groups",
                                     "cross_official_train_test_pixel_duplicate_groups"}},
                     ensure_ascii=False), flush=True)
    print(json.dumps({"duplicate_pixel_groups": len(duplicate_groups),
                      "cross_official_duplicate_groups": len(cross_official_groups)}), flush=True)


if __name__ == "__main__":
    main()
