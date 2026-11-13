"""Numerical checks for candidate/history alignment and missing data."""

import copy
import unittest

import numpy as np

from avito_recsys.features.history import HISTORY_FEATURE_NAMES, build_history_features


class FakeEmbeddings:
    def __init__(self):
        self.vectors = np.asarray([[127, 0], [0, 127], [-127, 0], [0, 0]], dtype=np.int8)

    def lookup(self, indices):
        indices = np.asarray(indices)
        values = np.zeros((len(indices), 2), dtype=np.float32)
        present = indices >= 0
        values[present] = self.vectors[indices[present]].astype(np.float32)
        return values


def make_feed():
    return {
        "item_id": [10, 20, 30, 0],
        "category_id": [1, 2, 3, 0],
        "item_id__embedding_idx": [0, 1, -1, 3],
        "history__item_id": [20, 10, 10, 0],
        "history__category_id": [2, 1, 1, 0],
        "history__event_type": [4, 7, 4, 0],
        "history__event_source": [0, 9, 9, 8],
        "history__item_id__embedding_idx": [1, 0, -1, 3],
    }


class HistoryFeaturesTest(unittest.TestCase):
    def test_identity_recency_and_weighted_preference(self):
        result = build_history_features(make_feed(), FakeEmbeddings())
        self.assertEqual(tuple(result), HISTORY_FEATURE_NAMES)
        np.testing.assert_array_equal(result["history_item_count"], [2, 1, 0, 0])
        np.testing.assert_array_equal(result["history_item_first_index"], [1, 0, -1, -1])
        np.testing.assert_allclose(result["history_item_recency"], [.5, 1, 0, 0])
        np.testing.assert_allclose(result["history_category_share"], [.5, .25, 0, 0])
        weights = np.exp2(-np.arange(4) / 32)
        self.assertAlmostEqual(float(result["history_category_weighted_share"][0]), float(weights[1:3].sum() / weights.sum()), places=6)
        for values in result.values():
            self.assertEqual(values.dtype, np.float32)
            self.assertEqual(values.shape, (4,))
            self.assertTrue(np.isfinite(values).all())

    def test_embedding_summaries_and_event_subsets(self):
        result = build_history_features(make_feed(), FakeEmbeddings())
        np.testing.assert_allclose(result["history_cosine_mean"], [2**-.5, 2**-.5, 0, 0], atol=1e-6)
        np.testing.assert_allclose(result["history_cosine_max"], [1, 1, 0, 0])
        np.testing.assert_allclose(result["history_cosine_category_mean"], [1, 1, 0, 0])
        np.testing.assert_array_equal(result["history_valid_embedding_count"], [2] * 4)
        np.testing.assert_array_equal(result["history_latest_type_count"], [2] * 4)
        np.testing.assert_allclose(result["history_latest_type_category_share"], [.5, .5, 0, 0])
        np.testing.assert_allclose(result["history_latest_type_cosine_mean"], [0, 1, 0, 0])
        np.testing.assert_allclose(result["history_latest_source_cosine_mean"], [1, 0, 0, 0])

    def test_empty_history_no_embedding_lookup_required(self):
        feed = make_feed()
        for name in tuple(feed):
            if name.startswith("history__"):
                feed[name] = []
        result = build_history_features(feed, None)
        for name, values in result.items():
            np.testing.assert_array_equal(values, [-1] * 4 if name.endswith("first_index") else [0] * 4)

    def test_missing_vectors_do_not_inflate_negative_maximum(self):
        feed = make_feed()
        feed["item_id__embedding_idx"] = [2, 2, -1, -1]
        feed["history__item_id__embedding_idx"] = [0, -1, 0, 3]
        result = build_history_features(feed, FakeEmbeddings())
        np.testing.assert_array_equal(result["history_cosine_max"], [-1, -1, 0, 0])

    def test_target_pos_and_candidate_order_are_not_features(self):
        feed = make_feed()
        reference = build_history_features(feed, FakeEmbeddings())
        changed = copy.deepcopy(feed)
        changed["target"] = [1, 0, 1, 0]
        changed["pos"] = [10, 4, 9, 0]
        order = [2, 0, 3, 1]
        for key in ("item_id", "category_id", "item_id__embedding_idx"):
            changed[key] = [changed[key][i] for i in order]
        actual = build_history_features(changed, FakeEmbeddings())
        for name in reference:
            np.testing.assert_array_equal(actual[name], reference[name][order])

    def test_alignment_and_history_length_are_validated(self):
        feed = make_feed()
        feed["history__event_type"] = [1]
        with self.assertRaisesRegex(ValueError, "History arrays"):
            build_history_features(feed, FakeEmbeddings())
        feed = make_feed()
        feed["category_id"] = [1]
        with self.assertRaisesRegex(ValueError, "Candidate"):
            build_history_features(feed, FakeEmbeddings())

    def test_all_missing_event_codes_keep_fixed_schema(self):
        feed = make_feed()
        feed["history__event_type"] = [0] * 4
        feed["history__event_source"] = [0] * 4
        result = build_history_features(feed, FakeEmbeddings())
        self.assertEqual(tuple(result), HISTORY_FEATURE_NAMES)
        for name, values in result.items():
            if name.startswith("history_latest_"):
                np.testing.assert_array_equal(values, [0] * 4)

    def test_signed_int8_category_type_and_source_codes_are_known(self):
        feed = make_feed()
        reference = build_history_features(feed, FakeEmbeddings())
        mappings = {
            "category_id": {0: 0, 1: -128, 2: -127, 3: -126},
            "history__category_id": {0: 0, 1: -128, 2: -127, 3: -126},
            "history__event_type": {0: 0, 4: -128, 7: -127},
            "history__event_source": {0: 0, 9: -128, 8: -127},
        }
        for key, mapping in mappings.items():
            feed[key] = np.asarray([mapping[value] for value in feed[key]], dtype=np.int8)
        actual = build_history_features(feed, FakeEmbeddings())
        for name in HISTORY_FEATURE_NAMES:
            with self.subTest(feature=name):
                np.testing.assert_array_equal(actual[name], reference[name])

    def test_negative_object_ids_do_not_become_known_categories(self):
        feed = make_feed()
        feed["item_id"][0] = -10
        feed["history__item_id"] = [20, -10, -10, 0]
        result = build_history_features(feed, FakeEmbeddings())
        np.testing.assert_array_equal(result["history_item_count"], [0, 1, 0, 0])
        np.testing.assert_array_equal(result["history_item_first_index"], [-1, 0, -1, -1])
        np.testing.assert_array_equal(result["history_item_recency"], [0, 1, 0, 0])
        self.assertEqual(float(result["history_item_weighted_share"][0]), 0.)


if __name__ == "__main__":
    unittest.main()
