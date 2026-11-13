"""Feature safety and optional tiny CPU CatBoost round trip."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
from avito_recsys.models.tabular import build_features


class FakeStore:
    def __init__(self):
        self.vectors = np.zeros((3, 128), dtype=np.int8)
        self.vectors[0] = 127
        self.vectors[1, 0] = 1

    def lookup(self, indices):
        result = np.zeros((len(indices), 128), dtype=np.float32)
        mask = np.asarray(indices) >= 0
        result[mask] = self.vectors[np.asarray(indices)[mask]].astype(np.float32)
        return result


def feed():
    return {"feed_id": 4, "item_id": [11, 22, 33, 44], "category_id": [1, 2, 1, 0],
            **{f"f{i}": [1.0, 3.0, 3.0, 0.0] for i in range(1, 6)},
            "item_id__embedding_idx": [0, 1, 2, -1], "user_embedding": [127] * 128,
            "target": [1, 0, 0, 1], "pos": [1, 7, 9, 12]}


class FeatureTests(unittest.TestCase):
    def test_int8_dot_is_computed_in_float32(self):
        features = build_features(feed(), FakeStore())
        self.assertEqual(features["embedding_dot"][0], 128 * 127 * 127)
        self.assertAlmostEqual(float(features["embedding_cosine"][0]), 1.0, places=5)

    def test_missing_and_zero_vectors(self):
        features = build_features(feed(), FakeStore())
        np.testing.assert_equal(features["embedding_missing"], [0, 0, 0, 1])
        np.testing.assert_equal(features["embedding_cosine"][-2:], [0, 0])
        self.assertTrue(all(np.isfinite(v).all() for k, v in features.items() if k != "category_id"))

    def test_candidates_permute_features_without_order_signal(self):
        original, permutation = feed(), np.asarray([3, 1, 0, 2])
        shuffled = dict(original)
        for key in ["item_id", "category_id", "item_id__embedding_idx", "target", "pos", *[f"f{i}" for i in range(1, 6)]]:
            shuffled[key] = np.asarray(original[key])[permutation].tolist()
        first, second = build_features(original, FakeStore()), build_features(shuffled, FakeStore())
        for name in first:
            np.testing.assert_equal(second[name], first[name][permutation], err_msg=name)

    def test_labels_ids_and_positions_do_not_change_features(self):
        original = feed()
        modified = {**original, "feed_id": 123, "item_id": [4, 3, 2, 1],
                    "target": [0, 1, 1, 0], "pos": [100, 80, 90, 10]}
        first, second = build_features(original, FakeStore()), build_features(modified, FakeStore())
        for key in first:
            np.testing.assert_equal(first[key], second[key], err_msg=key)
        self.assertFalse({"target", "pos", "feed_id", "item_id"} & first.keys())

    def test_tied_percentiles_and_category_share(self):
        features = build_features(feed(), FakeStore())
        np.testing.assert_allclose(features["f1__percentile"], [1 / 3, 2.5 / 3, 2.5 / 3, 0])
        np.testing.assert_equal(features["category_share"], [0.5, 0.25, 0.5, 0.25])

    def test_zero_user_and_constant_values_are_finite(self):
        original = feed()
        original["user_embedding"], original["f1"] = [0] * 128, [2] * 4
        result = build_features(original, FakeStore())
        np.testing.assert_equal(result["embedding_cosine"], [0] * 4)
        np.testing.assert_equal(result["f1__zscore"], [0] * 4)
        np.testing.assert_equal(result["f1__percentile"], [0.5] * 4)

    def test_misaligned_or_nonfinite_features_fail(self):
        for update in ({"f1": [1]}, {"f1": [1, 2, 3, float("nan")]},
                       {"item_id__embedding_idx": [-2, 0, 1, 2]}, {"category_id": [1]}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                build_features({**feed(), **update}, FakeStore())

    def test_optional_history_features_preserve_candidate_alignment(self):
        original = {**feed(), "history__item_id": [33, 11],
                    "history__category_id": [1, 1], "history__event_type": [1, 2],
                    "history__event_source": [1, 1], "history__item_id__embedding_idx": [2, 0]}
        features = build_features(original, FakeStore(), use_history=True)
        np.testing.assert_equal(features["history_item_count"], [1, 0, 1, 0])
        np.testing.assert_equal(features["history_category_count"], [2, 0, 2, 0])
        self.assertTrue(all(len(v) == 4 for v in features.values()))


@unittest.skipUnless(importlib.util.find_spec("catboost") and importlib.util.find_spec("polars"),
                     "Optional catboost and polars dependencies are required")
class CatBoostSmokeTests(unittest.TestCase):
    def test_tiny_cpu_model_and_schema_round_trip(self):
        import polars as pl
        from catboost import CatBoostRanker
        from avito_recsys.models.tabular import _pool
        features = build_features(feed(), FakeStore())
        schema = list(features)
        table = pl.DataFrame({"feed_id": [1] * 4 + [2] * 4,
                              "item_id": list(range(8)), "target": [1, 0, 0, 1] * 2,
                              **{k: v.tolist() * 2 for k, v in features.items()}})
        model = CatBoostRanker(iterations=3, depth=2, loss_function="YetiRank", task_type="CPU",
                               thread_count=1, verbose=False, allow_writing_files=False)
        model.fit(_pool(table, schema, labeled=True))
        scores = model.predict(_pool(table, schema, labeled=False))
        self.assertEqual(scores.shape, (8,))
        self.assertTrue(np.isfinite(scores).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            model.save_model(str(path))
            recovered = CatBoostRanker()
            recovered.load_model(str(path))
            np.testing.assert_allclose(recovered.predict(_pool(table, schema, labeled=False)), scores)
            self.assertEqual(recovered.feature_names_, schema)


if __name__ == "__main__":
    unittest.main()
