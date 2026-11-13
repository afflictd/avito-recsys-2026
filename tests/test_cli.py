"""CLI contracts, safe diagnostics, lazy imports, and synthetic I/O integration."""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from avito_recsys.cli import build_parser, main


class ParserTests(unittest.TestCase):
    def test_predict_defaults_and_all_models(self):
        for model in ("tabular", "history-attention", "slate-transformer"):
            args = build_parser().parse_args(["predict", "--model", model, "--data", "data",
                "--model-dir", "runs/model", "--output", "predictions.parquet"])
            self.assertEqual(args.model, model)
            self.assertEqual(args.split, "test")
            self.assertEqual(args.device, "cpu")
            self.assertIsNone(args.max_feeds)

    def test_blend_multiple_paths_and_weights(self):
        args = build_parser().parse_args(["blend", "--predictions", "a.parquet", "b.parquet",
                                          "--weights", "1", "2", "--output", "blend.parquet"])
        self.assertEqual(args.weights, [1.0, 2.0])
        self.assertEqual(args.method, "rank")
        self.assertEqual(args.predictions, [Path("a.parquet"), Path("b.parquet")])

    def test_missing_command_invalid_model_and_nonpositive_limits(self):
        invalid = [[], ["train", "--model", "unknown", "--data", "x", "--output", "y"],
                   ["audit", "--data", "x", "--output", "y", "--max-feeds", "0"]]
        for argv in invalid:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(argv)
            self.assertEqual(error.exception.code, 2)

    def test_help_succeeds_without_loading_frameworks(self):
        command = "import sys; from avito_recsys.cli import main; " \
                  "assert 'torch' not in sys.modules and 'catboost' not in sys.modules; main(['--help'])"
        result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("submission", result.stdout)
        self.assertIn("blend", result.stdout)

    def test_non_object_config_fails_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text("[]")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main(["train", "--model", "tabular", "--data", "unused",
                      "--output", str(Path(directory) / "run"), "--config", str(config)])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("JSON object", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_model_training_adapters(self):
        for model, module, function in (
            ("tabular", "tabular", "train"),
            ("history-attention", "history_attention", "train_history_attention"),
            ("slate-transformer", "slate_transformer", "train"),
        ):
            train = Mock(return_value={"model": model})
            fake = SimpleNamespace(**{function: train})
            with self.subTest(model=model), patch.dict(sys.modules, {f"avito_recsys.models.{module}": fake}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["train", "--model", model, "--data", "data", "--output", "run"]), 0)
            train.assert_called_once_with(Path("data"), Path("run"), config={})

    def test_tabular_gpu_inference_has_clear_error(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(["predict", "--model", "tabular", "--data", "unused", "--model-dir", "unused",
                  "--device", "cuda", "--output", str(Path(directory) / "predictions.parquet")])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--device cpu", stderr.getvalue())


@unittest.skipUnless(importlib.util.find_spec("polars") and importlib.util.find_spec("avito_recsys.metrics"),
                     "Shared Polars metrics module is required")
class SyntheticCliTests(unittest.TestCase):
    def test_rank_blend_cli_aligns_reordered_keys(self):
        import polars as pl
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = pl.DataFrame({"feed_id": [1, 1, 1], "item_id": [11, 12, 13],
                                  "score": [1.0, 2.0, 3.0]})
            second = pl.DataFrame({"feed_id": [1, 1, 1], "item_id": [13, 11, 12],
                                   "score": [300.0, 100.0, 200.0]})
            first.write_parquet(root / "a.parquet")
            second.write_parquet(root / "b.parquet")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["blend", "--predictions", str(root / "a.parquet"), str(root / "b.parquet"),
                             "--weights", "1", "2", "--method", "rank",
                             "--output", str(root / "blend.parquet")])
            self.assertEqual(code, 0)
            output = pl.read_parquet(root / "blend.parquet").sort("item_id")
            self.assertEqual(output["score"].to_list(), [0.0, 0.5, 1.0])

    def test_evaluate_and_submission_key_alignment(self):
        import polars as pl
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = pl.DataFrame({"feed_id": [1, 1, 2, 2], "item_id": [11, 12, 21, 22],
                                        "score": [3.0, 1.0, 2.0, 1.0]})
            labels = pl.DataFrame({"feed_id": [2, 1, 2, 1], "item_id": [22, 12, 21, 11],
                                   "target": [0, 0, 1, 1]})
            predictions.write_parquet(root / "pred.parquet")
            labels.write_parquet(root / "labels.parquet")
            labels.select("feed_id", "item_id").write_parquet(root / "sample.parquet")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["evaluate", "--predictions", str(root / "pred.parquet"),
                             "--labels", str(root / "labels.parquet"), "--output", str(root / "metrics.json")])
            self.assertEqual(code, 0)
            metrics = json.loads((root / "metrics.json").read_text())
            self.assertAlmostEqual(metrics["ndcg"], 1.0)
            self.assertEqual(metrics["feeds"], 2)
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["submission", "--predictions", str(root / "pred.parquet"),
                             "--sample", str(root / "sample.parquet"), "--output", str(root / "submission.parquet")])
            self.assertEqual(code, 0)
            result = pl.read_parquet(root / "submission.parquet")
            self.assertEqual(result.schema, {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
            self.assertEqual(result["item_id"].to_list(), [22, 12, 21, 11])

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            output.write_text("preserve me")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["evaluate", "--predictions", "missing", "--labels", "missing", "--output", str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(output.read_text(), "preserve me")


if __name__ == "__main__":
    unittest.main()
