import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from avito_recsys.features.collaborative import FEATURE_NAMES, TemporalStatistics


def feed(timestamp, targets, items=None, user=1, categories=None):
    items = list(range(1, len(targets) + 1)) if items is None else items
    return {
        "feed_id": timestamp,
        "timestamp": timestamp,
        "user_id": user,
        "item_id": items,
        "category_id": [1] * len(items) if categories is None else categories,
        "target": targets,
    }


class TemporalStatisticsTests(unittest.TestCase):
    def test_future_and_current_targets_do_not_change_training_features(self):
        original = [feed(1, [1, 0]), feed(2, [0, 1]), feed(3, [1, 1])]
        changed = copy.deepcopy(original)
        changed[1]["target"] = [1, 0]
        changed[2]["target"] = [0, 0]
        before = list(TemporalStatistics().iter_training_features(original))
        after = list(TemporalStatistics().iter_training_features(changed))
        for i in (0, 1):
            for name in FEATURE_NAMES:
                np.testing.assert_array_equal(before[i][1][name], after[i][1][name])
        self.assertEqual(before[0][1]["collab_item_rate"].tolist(), [0.5, 0.5])

    def test_tied_timestamps_cannot_see_each_others_labels(self):
        state = TemporalStatistics(prior_strength=2)
        results = list(state.iter_training_features([
            feed(1, [1]), feed(1, [0]), feed(2, [0]),
        ]))
        for i in (0, 1):
            self.assertEqual(results[i][1]["collab_item_seen"].tolist(), [0])
            self.assertEqual(results[i][1]["collab_item_rate"].tolist(), [0.5])
        self.assertAlmostEqual(float(results[2][1]["collab_item_log_impressions"][0]), np.log(3), places=6)

    def test_frozen_transform_ignores_labels_and_rejects_past(self):
        state = TemporalStatistics().fit([feed(1, [1, 0])])
        metadata = state.metadata()
        first = feed(2, [0, 0])
        second = feed(2, [1, 1])
        for name, values in state.transform_feed(first).items():
            np.testing.assert_array_equal(values, state.transform_feed(second)[name])
        self.assertEqual(metadata, state.metadata())
        with self.assertRaises(ValueError):
            state.transform_feed(feed(1, [0]))

    def test_unknown_ids_are_never_accumulated(self):
        state = TemporalStatistics().fit([feed(1, [1], items=[0], user=0, categories=[0])])
        self.assertTrue(all(not table for table in state.tables.values()))
        features = state.transform_feed(feed(2, [0], items=[0], user=0, categories=[0]))
        self.assertEqual(features["collab_item_seen"].tolist(), [0])
        self.assertAlmostEqual(float(features["collab_item_rate"][0]), state.global_rate, places=6)

    def test_negative_category_is_known_and_survives_state_round_trip(self):
        state = TemporalStatistics(prior_strength=2).fit([
            feed(1, [1, 0], categories=[-3, 2]),
        ])
        probe = feed(2, [0, 0], categories=[-3, 0])
        features = state.transform_feed(probe)
        self.assertEqual(features["collab_category_seen"].tolist(), [1, 0])
        self.assertEqual(features["collab_user_category_seen"].tolist(), [1, 0])
        self.assertEqual(features["collab_user_category_share"].tolist(), [0.5, 0])
        self.assertAlmostEqual(float(features["collab_category_rate"][0]), 2 / 3, places=6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signed-categories.json"
            state.save(path)
            loaded = TemporalStatistics.load(path)
        self.assertEqual(loaded.tables["category"][(-3,)], [1, 1])
        self.assertEqual(loaded.tables["user_category"][(1, -3)], [1, 1])
        for name, values in features.items():
            np.testing.assert_array_equal(values, loaded.transform_feed(probe)[name])

    def test_negative_category_tied_timestamp_features_ignore_current_labels(self):
        original = [feed(1, [1], categories=[-3]), feed(1, [0], categories=[-3])]
        changed = copy.deepcopy(original)
        changed[0]["target"] = [0]
        changed[1]["target"] = [1]
        before = list(TemporalStatistics().iter_training_features(original))
        after = list(TemporalStatistics().iter_training_features(changed))
        for index in (0, 1):
            self.assertEqual(before[index][1]["collab_category_seen"].tolist(), [0])
            for name in FEATURE_NAMES:
                np.testing.assert_array_equal(before[index][1][name], after[index][1][name])

    def test_negative_user_and_item_ids_remain_invalid(self):
        for invalid in (feed(1, [1], user=-1), feed(1, [1], items=[-1])):
            with self.assertRaisesRegex(ValueError, "User and item IDs"):
                TemporalStatistics().fit([invalid])

    def test_capacity_is_explicit_and_existing_ids_continue_updating(self):
        state = TemporalStatistics(max_keys_per_table=1)
        state.fit([feed(1, [1, 0], items=[1, 2]), feed(2, [0], items=[1])])
        self.assertEqual(state.tables["item"], {(1,): [2, 1]})
        self.assertEqual(state.metadata()["dropped_new_key_updates"]["item"], 1)
        self.assertTrue(all(len(table) <= 1 for table in state.tables.values()))

    def test_state_round_trip_preserves_predictions_and_cutoff(self):
        state = TemporalStatistics(prior_strength=3, max_keys_per_table=10)
        state.fit([feed(1, [1, 0]), feed(2, [1])])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            state.save(path)
            loaded = TemporalStatistics.load(path)
        self.assertEqual(state.metadata(), loaded.metadata())
        for name, values in state.transform_feed(feed(3, [0, 0])).items():
            np.testing.assert_array_equal(values, loaded.transform_feed(feed(3, [0, 0]))[name])

    def test_training_rejects_decreasing_or_reopened_timestamps(self):
        with self.assertRaises(ValueError):
            list(TemporalStatistics().iter_training_features([feed(2, [1]), feed(1, [0])]))
        state = TemporalStatistics().fit([feed(1, [1])])
        with self.assertRaises(ValueError):
            state.fit([feed(1, [0])])

    def test_alignment_empty_candidates_and_float32(self):
        state = TemporalStatistics().fit([feed(1, [1])])
        features = state.transform_feed(feed(2, []))
        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertTrue(all(array.shape == (0,) and array.dtype == np.float32 for array in features.values()))
        with self.assertRaises(ValueError):
            state.fit([feed(2, [1], categories=[])])

    def test_tie_buffer_limit_rejects_group_without_updating_it(self):
        state = TemporalStatistics(max_tied_feeds=1)
        with self.assertRaises(ValueError):
            state.fit([feed(1, [1]), feed(1, [0])])
        self.assertEqual(state.impressions, 0)


if __name__ == "__main__":
    unittest.main()
