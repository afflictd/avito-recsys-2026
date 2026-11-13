"""Kaggle staging must be private, select T4 x2, and keep real data external."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SPEC = importlib.util.spec_from_file_location("prepare_kaggle_job", SCRIPTS / "prepare_kaggle_job.py")
JOB = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    SPEC.loader.exec_module(JOB)


class KaggleJobTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "job"

    def test_synthetic_job_is_private_and_requires_two_t4(self):
        result = JOB.prepare(self.output, "exampleuser")
        self.assertTrue(result["synthetic"])
        self.assertFalse(result["uploaded"])
        metadata = json.loads((self.output / "kernel/kernel-metadata.json").read_text())
        self.assertIs(metadata["is_private"], True)
        self.assertIs(metadata["enable_gpu"], True)
        self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")
        self.assertEqual(metadata["dataset_sources"], ["exampleuser/avito-recsys-code"])
        notebook = json.loads((self.output / "kernel/kaggle_train.ipynb").read_text(encoding="utf-8"))
        self.assertIn("SYNTHETIC_SMOKE = True", "".join(notebook["cells"][1]["source"]))
        self.assertTrue((self.output / "code-dataset/avito-recsys-2026.bundle").is_file())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "kaggle-cell", "exec")

    def test_real_job_references_external_data_without_packaging_it(self):
        result = JOB.prepare(self.output, "exampleuser", data_source="exampleuser/private-data",
                             data_subdir="nested/competition", model="slate-transformer")
        self.assertFalse(result["synthetic"])
        notebook = json.loads((self.output / "kernel/kaggle_train.ipynb").read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][1]["source"])
        self.assertIn('/kaggle/input/private-data/nested/competition', source)
        self.assertIn('SYNTHETIC_SMOKE = False', source)
        self.assertIn('MODEL = "slate-transformer"', source)
        self.assertEqual(len(list((self.output / "code-dataset").iterdir())), 2)

    def test_invalid_paths_and_existing_outputs_are_rejected(self):
        for kwargs in ({"data_subdir": "../outside"}, {"data_source": "bad"}, {"model": "unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                JOB.prepare(self.output, "exampleuser", **kwargs)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            JOB.prepare(self.output, "exampleuser")

    def test_notebook_resolves_nested_input_mount_and_rejects_ambiguity(self):
        JOB.prepare(self.output, "exampleuser")
        notebook = json.loads((self.output / "kernel/kaggle_train.ipynb").read_text(encoding="utf-8"))
        inputs = Path(self.temp.name) / "input"
        bundle = inputs / "datasets/exampleuser/avito-recsys-code/avito-recsys-2026.bundle"
        bundle.parent.mkdir(parents=True)
        bundle.touch()
        source = "".join(notebook["cells"][1]["source"]).replace('Path("/kaggle/input")', f'Path({str(inputs)!r})')
        namespace = {}
        exec(compile(source, "kaggle-parameters", "exec"), namespace)
        self.assertEqual(namespace["CODE_ARCHIVE"], bundle.resolve())
        other = inputs / "other/avito-recsys-2026.bundle"
        other.parent.mkdir()
        other.touch()
        with self.assertRaises(FileNotFoundError):
            exec(compile(source, "kaggle-parameters", "exec"), {})


if __name__ == "__main__":
    unittest.main()
