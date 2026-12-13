"""Offline checks for the asset gate. These use tiny temporary files."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kudapool import assets


class AssetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.lock = self.root / "assets.lock.json"
        self.files = {}
        for source in assets.SOURCES.values():
            folder = self.root / source["path"]
            folder.mkdir(parents=True)
            for name in source["files"]:
                self.files[name] = folder / name
                self.files[name].write_bytes(name.encode())
        pins = {name: hashlib.sha256(name.encode()).hexdigest() for name in assets.EXPECTED}
        self.enterContext(patch.dict(assets.EXPECTED, pins))
        self.lock.write_text(json.dumps(assets.manifest(self.root)))

    def test_offline_verification(self):
        verified = assets.verify(self.root, self.lock)
        self.assertEqual(verified["model"]["files"]["config.json"]["bytes"], 11)
        self.assertNotIn(str(self.root), self.lock.read_text())

    def test_missing_tokenizer(self):
        self.files["tokenizer.json"].unlink()
        with self.assertRaises(FileNotFoundError):
            assets.verify(self.root, self.lock)

    def test_corrupt_config_same_size(self):
        self.files["config.json"].write_bytes(b"config.JSon")
        with self.assertRaisesRegex(ValueError, "config.json"):
            assets.verify(self.root, self.lock)

    def test_both_external_hashes_checked_before_lock_creation(self):
        for name in assets.EXPECTED:
            with self.subTest(name=name):
                self.files[name].write_bytes(b"truncated")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    assets.manifest(self.root)
                self.files[name].write_bytes(name.encode())

    def test_changed_revision(self):
        data = json.loads(self.lock.read_text())
        data["dataset"]["revision"] = "main"
        self.lock.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "metadata"):
            assets.verify(self.root, self.lock)
