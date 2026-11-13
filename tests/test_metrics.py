"""Numerical ranking checks and strict candidate-key validation."""

import unittest

import numpy as np
import polars as pl

from avito_recsys.metrics import evaluate_predictions, ndcg, validate_predictions


def predictions():
    return pl.DataFrame({"feed_id": [1, 1, 2, 2, 2], "item_id": [10, 11, 10, 12, 13], "score": [1., 0., 3., 2., 1.]})


def labels():
    return pl.DataFrame({"feed_id": [1, 1, 2, 2, 2], "item_id": [10, 11, 10, 12, 13], "target": [1, 0, 0, 0, 1]})


class NdcgTest(unittest.TestCase):
    def test_pessimistic_ties_and_empty_positive_rule(self):
        self.assertAlmostEqual(ndcg([1, 0], [0., 0.]), 1 / np.log2(3))
        self.assertAlmostEqual(ndcg([0, 1], [0., 0.]), 1 / np.log2(3))
        self.assertEqual(ndcg([1, 0], [0., 0.], cutoff=1), 0.)
        self.assertEqual(ndcg([0, 0], [2., 1.]), 1.)

    def test_cutoff_ideal_and_integer_scores(self):
        self.assertEqual(ndcg([1, 1, 0], [3, 2, 1], cutoff=2), 1.)
        self.assertEqual(ndcg([1, 0], [3, 2], cutoff=30), 1.)
        self.assertAlmostEqual(ndcg([0, 1, 1], [3, 2, 1], cutoff=2), (1 / np.log2(3)) / (1 + 1 / np.log2(3)))

    def test_invalid_vectors(self):
        for target, score in (([], []), ([1], [1., 2.]), ([[1]], [[1.]]), ([2], [1.]), ([np.nan], [1.]), ([1], [np.inf]), ([1], ["1"])):
            with self.subTest(target=target, score=score), self.assertRaises(ValueError):
                ndcg(target, score)
        for cutoff in (0, -1, 1.5, True, "10"):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                ndcg([1], [1.], cutoff=cutoff)

    def test_macro_mean_not_candidate_weighted(self):
        result = evaluate_predictions(predictions(), labels())
        self.assertEqual(result["feeds"], 2)
        self.assertEqual(result["rows"], 5)
        self.assertAlmostEqual(result["ndcg"], .75)
        self.assertNotAlmostEqual(result["ndcg"], (2 * 1. + 3 * .5) / 5)

    def test_order_invariance_and_integer_key_widths(self):
        expected = evaluate_predictions(predictions(), labels())
        actual = evaluate_predictions(predictions().reverse().with_columns(pl.col("feed_id").cast(pl.Int32)), labels().reverse())
        self.assertEqual(actual, expected)
        result = validate_predictions(predictions().with_columns(pl.lit(None).alias("ignored")))
        self.assertEqual(result.columns, ["feed_id", "item_id", "score"])

    def test_full_metric_is_separate_from_cutoffs(self):
        predicted = pl.DataFrame({"feed_id": [1] * 31, "item_id": list(range(31)), "score": list(range(31, 0, -1))})
        labeled = predicted.select("feed_id", "item_id").with_columns(pl.Series("target", [False] * 30 + [True]))
        result = evaluate_predictions(predicted, labeled)
        self.assertAlmostEqual(result["ndcg"], 1 / np.log2(32))
        self.assertEqual(result["ndcg_at_10"], 0.)
        self.assertEqual(result["ndcg_at_30"], 0.)

    def test_duplicate_mismatched_missing_and_invalid_values(self):
        bad_predictions = [
            pl.concat([predictions(), predictions().head(1)]),
            predictions().with_columns(pl.when(pl.col("item_id") == 13).then(99).otherwise(pl.col("item_id")).alias("item_id")),
            predictions().head(4),
            predictions().with_columns(pl.lit(float("nan")).alias("score")),
            predictions().with_columns(pl.lit(None).alias("score")),
            predictions().with_columns(pl.col("feed_id").cast(pl.Float64)),
            predictions().with_columns(pl.col("score").cast(pl.String)),
            predictions().drop("item_id"),
            predictions().head(0),
        ]
        for frame in bad_predictions:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate_predictions(frame, labels())
        bad_labels = [
            pl.concat([labels(), labels().head(1)]),
            labels().with_columns(pl.lit(2).alias("target")),
            labels().with_columns(pl.lit(float("nan")).alias("target")),
            labels().with_columns(pl.lit(float("inf")).alias("target")),
            labels().with_columns(pl.lit(None).alias("target")),
            labels().with_columns(pl.col("target").cast(pl.String)),
        ]
        for frame in bad_labels:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                evaluate_predictions(predictions(), frame)


if __name__ == "__main__":
    unittest.main()
