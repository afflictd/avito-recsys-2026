"""Code bundle exclusions and snapshot provenance, without external services."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_kaggle_bundle.py"
_SPEC = importlib.util.spec_from_file_location("kaggle_bundle_builder", _SCRIPT)
_BUILDER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BUILDER)


class KaggleBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        self.write("README.md", "Synthetic test repository\n")
        self.write("pyproject.toml", "[project]\nname='fixture'\n")
        self.write("src/example.py", "value = 42\n")
        self.write("configs/model.json", '{"depth": 2}\n')
        self.write("scripts/train.py", "print('fixture')\n")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_manifest_matches_archive_bytes_and_sensitive_paths_are_excluded(self):
        sensitive_names = [
            "data/sample.json", "runs/config.json", "artifacts/result.json",
            "materials/source.py", "configs/kaggle.json", "configs/auth.json",
            "configs/secrets.json", "configs/access_token.json", "configs/.env.json",
            "configs/nested/credentials/client.json", "src/private_key.py",
            "src/data/raw.json", "src/__pycache__/cached.py", "scripts/secrets/dump.py",
        ]
        for name in sensitive_names:
            self.write(name, "DO NOT PACKAGE")
        with patch.object(_BUILDER, "_git_provenance", return_value={"git_revision": "abc123", "git_dirty": True}):
            output = _BUILDER.build(self.root / "artifacts" / "bundle.zip", root=self.root)
        with ZipFile(output) as archive:
            names = set(archive.namelist())
            expected = {"README.md", "pyproject.toml", "src/example.py", "configs/model.json", "scripts/train.py"}
            self.assertEqual(names, expected | {"bundle_manifest.json"})
            manifest = json.loads(archive.read("bundle_manifest.json"))
            self.assertEqual(manifest["git_revision"], "abc123")
            self.assertIs(manifest["git_dirty"], True)
            self.assertEqual(manifest["content"], "code-only")
            self.assertEqual({entry["path"] for entry in manifest["files"]}, expected)
            for entry in manifest["files"]:
                content = archive.read(entry["path"])
                self.assertEqual(entry["sha256"], hashlib.sha256(content).hexdigest())
                self.assertEqual(entry["bytes"], len(content))

    def test_symlinks_to_external_files_are_excluded(self):
        external = Path(self.temporary.name) / "external.json"
        external.write_text("external sensitive content")
        try:
            (self.root / "configs" / "external.json").symlink_to(external)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows requires Developer Mode or symlink privileges")
            raise
        output = _BUILDER.build(self.root / "bundle.zip", root=self.root)
        with ZipFile(output) as archive:
            self.assertNotIn("configs/external.json", archive.namelist())

    def test_output_never_overwrites_an_existing_file(self):
        output = self.root / "existing.zip"
        output.write_bytes(b"keep this")
        with self.assertRaises(FileExistsError):
            _BUILDER.build(output, root=self.root)
        self.assertEqual(output.read_bytes(), b"keep this")

    def test_git_unavailable_is_explicit_not_a_clean_revision(self):
        with patch.object(_BUILDER.subprocess, "run", side_effect=OSError("git missing")):
            self.assertEqual(_BUILDER._git_provenance(self.root), {"git_revision": None, "git_dirty": None})


if __name__ == "__main__":
    unittest.main()
