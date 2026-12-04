import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bootstrap_amia


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".cache/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def archive(self, extra_name="train/train/a.png"):
        contents = {name: b"image_id\na\n" for name in
                    ("train.csv", "test.csv", "img_size.csv", "sample_submission.csv")}
        archive = self.root / "source.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for name, value in contents.items():
                output.writestr(name, value)
            output.writestr(extra_name, b"image placeholder; no decoding in bootstrap")
        config = {"dataset": {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                               "file_count": 5, "metadata": {
                                   name: {"sha256": hashlib.sha256(value).hexdigest()}
                                   for name, value in contents.items()}}}
        return archive, config

    def test_fresh_checkout_initialization_and_preserved_completion(self):
        archive, config = self.archive()
        manifests, metadata = self.root / "manifests", self.root / "metadata"
        bootstrap_amia.initialize(archive, config, manifests, metadata)
        self.assertEqual({item.name for item in metadata.iterdir()}, set(config["dataset"]["metadata"]))
        listing = json.loads((manifests / "amia-official-files.json").read_text())
        self.assertEqual(len(listing["files"]), 5)
        self.assertIn("Local ZIP", listing["provenance"])
        status = manifests / "preparation_status.json"
        status.write_text('{"state":"data_ready","verified_images":15000}\n')
        inspection = manifests / "metadata-inspection.json"
        original_inspection = inspection.read_bytes()
        bootstrap_amia.initialize(archive, config, manifests, metadata)
        self.assertEqual(json.loads(status.read_text())["state"], "data_ready")
        self.assertEqual(inspection.read_bytes(), original_inspection)

    def test_changed_archive_rejected_before_writing(self):
        archive, config = self.archive()
        with archive.open("ab") as output:
            output.write(b"changed")
        manifests = self.root / "manifests"
        with self.assertRaisesRegex(ValueError, "ZIP differs"):
            bootstrap_amia.initialize(archive, config, manifests, self.root / "metadata")
        self.assertFalse(manifests.exists())

    def test_original_metadata_and_archive_paths_are_protected(self):
        archive, config = self.archive()
        metadata = self.root / "metadata"
        metadata.mkdir()
        original = metadata / "train.csv"
        original.write_bytes(b"preserve this")
        with self.assertRaisesRegex(ValueError, "Refusing to replace"):
            bootstrap_amia.initialize(archive, config, self.root / "manifests", metadata)
        self.assertEqual(original.read_bytes(), b"preserve this")
        archive, config = self.archive("../outside.png")
        with self.assertRaisesRegex(ValueError, "Unsafe archive"):
            bootstrap_amia.initialize(archive, config, self.root / "manifests", metadata)
        self.assertFalse((self.root / "outside.png").exists())

    def test_split_digest_detects_changed_membership(self):
        ids = self.root / "train_ids.csv"
        ids.write_bytes(b"image_id\na\nb\n")
        config = {"splits": {"train": {"path": ids.name,
                    "sha256": hashlib.sha256(ids.read_bytes()).hexdigest()}}}
        with patch.object(bootstrap_amia, "ROOT", self.root):
            bootstrap_amia.verify_splits(config)
            ids.write_bytes(b"image_id\na\nc\n")
            with self.assertRaisesRegex(ValueError, "Fixed split differs"):
                bootstrap_amia.verify_splits(config)


if __name__ == "__main__":
    unittest.main()
