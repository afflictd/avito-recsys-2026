"""Alignment, scale invariance, tie ranks, and blend parameter validation."""

import unittest

import numpy as np
import polars as pl

from avito_recsys.ensemble import blend_predictions


def frame(scores=(1., 1., 3., 100.)):
    return pl.DataFrame({"feed_id": [1, 1, 1, 2], "item_id": [10, 11, 12, 20], "score": scores})


class EnsembleTest(unittest.TestCase):
    def test_average_ties_and_singleton(self):
        result = blend_predictions([frame()])
        np.testing.assert_allclose(result["score"].to_numpy(), [.25, .25, 1., .5])

    def test_key_alignment_weighted_scores_and_reference_order(self):
        first = frame((1., 2., 3., 4.))
        second = frame((4., 3., 2., 1.)).reverse()
        result = blend_predictions([first, second], weights=[1., 3.], method="score")
        np.testing.assert_allclose(result["score"].to_numpy(), [3.25, 2.75, 2.25, 1.75])
        self.assertEqual(result["item_id"].to_list(), [10, 11, 12, 20])

    def test_rank_scale_invariance_and_zero_weight(self):
        original = frame()
        scaled = original.with_columns((pl.col("score") * 1000 + pl.col("feed_id") * 555).alias("score"))
        expected = blend_predictions([original])
        actual = blend_predictions([original, scaled], weights=[1e308, 1e308])
        np.testing.assert_array_equal(expected["score"].to_numpy(), actual["score"].to_numpy())
        actual = blend_predictions([original, frame((100., 3., 2., 1.))], weights=[1., 0.])
        np.testing.assert_array_equal(expected["score"].to_numpy(), actual["score"].to_numpy())

    def test_invalid_weights_or_method(self):
        for weights in ([0., 0.], [-1., 2.], [np.nan, 1.], [np.inf, 1.], [1.], [[1., 1.]], ["bad", 1.]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                blend_predictions([frame(), frame()], weights=weights)
        with self.assertRaises(ValueError):
            blend_predictions([frame()], method="unknown")
        with self.assertRaises(ValueError):
            blend_predictions([])

    def test_exact_key_coverage_required_even_when_weight_zero(self):
        bad = frame().with_columns(pl.when(pl.col("item_id") == 20).then(99).otherwise(pl.col("item_id")).alias("item_id"))
        for second in (bad, frame().head(3), pl.concat([frame(), frame().head(1)])):
            with self.subTest(frame=second), self.assertRaises(ValueError):
                blend_predictions([frame(), second], weights=[1., 0.])


if __name__ == "__main__":
    unittest.main()
