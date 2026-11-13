"""Synthetic integration tests; scores do not measure competition performance."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic_data.py"
_SPEC = importlib.util.spec_from_file_location("synthetic_data_generator", _SCRIPT)
_GENERATOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GENERATOR)
HAS_CORE = all(importlib.util.find_spec(name) is not None for name in ("polars", "pyarrow"))
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_CORE, "Core Parquet dependencies are unavailable")
class SyntheticDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "competition"
        self.report = _GENERATOR.make_synthetic_data(self.root)

    def test_schema_alignment_time_and_split_embedding_indices(self):
        import polars as pl
        from avito_recsys.data import EmbeddingStore, flatten_candidates, iter_feeds

        all_ids, time_ranges, item_one_rows, shared_vectors = set(), [], [], []
        for split, expected in (("train", 6), ("val", 3), ("test", 2)):
            feeds = list(iter_feeds(self.root, split))
            self.assertEqual(len(feeds), expected)
            self.assertTrue(all(len(feed["item_id"]) >= 5 for feed in feeds))
            self.assertTrue(any(not feed["history__item_id"] for feed in feeds))
            self.assertTrue(any(feed["history__item_id"] for feed in feeds))
            ids = {feed["feed_id"] for feed in feeds}
            self.assertFalse(ids & all_ids)
            all_ids.update(ids)
            time_ranges.append((min(feed["timestamp"] for feed in feeds), max(feed["timestamp"] for feed in feeds)))
            for feed in feeds:
                self.assertEqual("target" in feed, split != "test")
                self.assertEqual("pos" in feed, split == "train")
                if "target" in feed:
                    self.assertGreater(sum(feed["target"]), 0)
                history_size = len(feed["history__item_id"])
                self.assertTrue(all(len(values) == history_size for name, values in feed.items() if name.startswith("history__")))
            flattened = flatten_candidates(feeds)
            self.assertEqual(flattened.height, self.report["splits"][split]["candidates"])
            store = EmbeddingStore(self.root, split)
            self.addCleanup(store.close)
            np.testing.assert_array_equal(store.lookup([-1]), np.zeros((1, 128), dtype=np.float32))
            first = feeds[0]
            item_one_rows.append(first["item_id__embedding_idx"][first["item_id"].index(1)])
            shared_vectors.append({
                item: store.lookup([row])[0] for item, row in
                zip(first["item_id"], first["item_id__embedding_idx"])
                if row >= 0
            })
            if split == "test":
                sample = pl.read_parquet(self.root / "sample_submission.parquet")
                self.assertEqual(sample.schema, {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
                self.assertEqual(sample.select("feed_id", "item_id").rows(), flattened.select("feed_id", "item_id").rows())
        self.assertLess(time_ranges[0][1], time_ranges[1][0])
        self.assertLess(time_ranges[1][1], time_ranges[2][0])
        self.assertGreater(len(set(item_one_rows)), 1)
        common_items = set.intersection(*(set(values) for values in shared_vectors))
        self.assertTrue(common_items)
        for item in common_items:
            for vectors in shared_vectors[1:]:
                np.testing.assert_array_equal(shared_vectors[0][item], vectors[item])

    def test_existing_output_is_never_overwritten(self):
        original = (self.root / "synthetic_manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            _GENERATOR.make_synthetic_data(self.root)
        self.assertEqual((self.root / "synthetic_manifest.json").read_bytes(), original)

    @unittest.skipUnless(HAS_CATBOOST, "Optional CatBoost dependency is unavailable")
    def test_full_tabular_train_predict_evaluate_and_submission(self):
        import polars as pl
        from avito_recsys.artifacts import write_submission
        from avito_recsys.data import flatten_candidates, iter_feeds
        from avito_recsys.metrics import evaluate_predictions
        from avito_recsys.models import tabular

        run_dir = Path(self.temporary.name) / "tabular_run"
        report = tabular.train(self.root, run_dir, {
            "iterations": 3, "depth": 2, "thread_count": 1, "verbose": False,
            "early_stopping_rounds": 2, "use_history": True,
        })
        self.assertEqual(report["train_feeds"], 6)
        self.assertEqual(report["val_feeds"], 3)
        val_predictions = tabular.predict(self.root, run_dir, split="val")
        labels = flatten_candidates(iter_feeds(self.root, "val")).select("feed_id", "item_id", "target")
        quality = evaluate_predictions(val_predictions, labels)
        self.assertEqual(quality["feeds"], 3)
        for metric in ("ndcg", "ndcg_at_10", "ndcg_at_30"):
            self.assertTrue(0 <= quality[metric] <= 1)
        test_predictions = tabular.predict(self.root, run_dir, split="test")
        submission_path = Path(self.temporary.name) / "submission.parquet"
        write_submission(test_predictions.reverse(), self.root / "sample_submission.parquet", submission_path)
        submission = pl.read_parquet(submission_path)
        self.assertEqual(submission.height, self.report["splits"]["test"]["candidates"])
        self.assertTrue(submission["score"].is_finite().all())
        self.assertEqual(submission.schema, {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
        expected_keys = pl.read_parquet(self.root / "sample_submission.parquet").select("feed_id", "item_id")
        self.assertEqual(submission.select("feed_id", "item_id").rows(), expected_keys.rows())
        for artifact in ("model.cbm", "feature_schema.json", "config.json", "metrics.json", "run.json", "val_predictions.parquet"):
            self.assertTrue((run_dir / artifact).is_file(), artifact)
        self.assertEqual(json.loads((run_dir / "feature_schema.json").read_text())["use_history"], True)
        with self.assertRaises((ValueError, FileExistsError)):
            write_submission(test_predictions, self.root / "sample_submission.parquet", submission_path)

    @unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependency is unavailable")
    def test_tiny_slate_training_and_checkpoint_inference(self):
        from avito_recsys.models import slate_transformer as slate

        run_dir = Path(self.temporary.name) / "slate_run"
        report = slate.train(self.root, run_dir, {
            "device": "cpu", "epochs": 1, "batch_size": 2,
            "width": 8, "layers": 1, "heads": 2, "dropout": 0.0,
        })
        self.assertEqual(report["train_feeds"], 6)
        predictions = slate.predict(self.root, run_dir)
        self.assertEqual(predictions.height, self.report["splits"]["test"]["candidates"])
        self.assertTrue(predictions["score"].is_finite().all())

    @unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependency is unavailable")
    def test_tiny_history_attention_training_and_checkpoint_inference(self):
        from avito_recsys.models.history_attention import train_history_attention, predict_history_attention

        run_dir = Path(self.temporary.name) / "history_attention_run"
        report = train_history_attention(self.root, run_dir, {
            "device": "cpu", "epochs": 1, "batch_size": 2, "width": 8,
            "heads": 2, "dropout": 0.0, "amp": False, "multi_gpu": False,
        })
        self.assertEqual(report["train_feeds"], 6)
        predictions = predict_history_attention(self.root, run_dir / "model.pt")
        self.assertEqual(predictions.height, self.report["splits"]["test"]["candidates"])
        self.assertTrue(predictions["score"].is_finite().all())


if __name__ == "__main__":
    unittest.main()
