"""CPU-only structural audit checks; no real competition data needed."""

import json
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from avito_recsys.audit import audit_dataset, audit_feeds


def feed(feed_id=1, user_id=10, items=None, history=None, target=True):
    items = [1, 2, 3, 4, 5] if items is None else items
    history = [1, 9] if history is None else history
    result = {
        "feed_id": feed_id, "user_id": user_id, "timestamp": 1788652800,
        "item_id": items,
        "category_id": [1] * len(items),
        **{f"f{i}": [0.0] * len(items) for i in range(1, 6)},
        "item_id__embedding_idx": list(range(len(items))),
        "user_embedding": [0] * 128,
        "history__item_id": history,
        "history__category_id": [1] * len(history),
        "history__event_type": [1] * len(history),
        "history__event_source": [1] * len(history),
        "history__item_id__embedding_idx": list(range(len(history))),
    }
    if target:
        result["target"] = [1] + [0] * (len(items) - 1)
    return result


class AuditFeedsTest(unittest.TestCase):
    def test_counts_missing_and_summary_from_single_pass(self):
        first = feed(feed_id=0, user_id=0, items=[0, 2, 3, 4, 5], history=[0, 2])
        first["item_id__embedding_idx"] = [-1, 1, 2, 3, 4]
        first["history__item_id__embedding_idx"] = [-1, 1]
        second = feed(feed_id=2, history=[])
        second["timestamp"] += 100
        traversed = []

        def source():
            for value in (first, second):
                traversed.append(value["feed_id"])
                yield value

        report = audit_feeds(source())
        self.assertEqual(traversed, [0, 2])
        self.assertEqual(report["feeds"], 2)
        self.assertEqual(report["candidates"], 10)
        self.assertEqual(report["history_length"]["mean"], 1)
        self.assertEqual(report["empty_histories"], 1)
        self.assertEqual(report["targets"]["positive_fraction"], 0.2)
        self.assertEqual(report["missing_embeddings"]["candidates"]["fraction"], 0.1)
        self.assertEqual(report["missing_embeddings"]["history"]["fraction"], 0.5)
        self.assertEqual(report["unknown_ids"]["users"]["count"], 1)
        self.assertEqual(report["unknown_ids"]["candidates"]["count"], 1)
        self.assertEqual(report["distinct_ids"]["feed"], 2)
        self.assertEqual(report["distinct_ids"]["candidate_item"], 5)
        self.assertEqual(report["timestamps"]["max"] - report["timestamps"]["min"], 100)
        self.assertTrue(report["timestamps"]["min_utc"].endswith("+00:00"))
        self.assertEqual(report["issues"], {})
        json.dumps(report, allow_nan=False)

    def test_invalid_structure_and_targets_are_reported(self):
        value = feed(items=[1, 1, 2, 3], history=list(range(257)))
        value["f1"] = [float("nan")]
        value["target"] = [0, 2]
        value["user_embedding"] = [0] * 127
        value["item_id__embedding_idx"] = [-2] * 4
        value["pos"] = [0]
        report = audit_feeds([value], split="val")
        for issue in (
            "fewer_than_five_candidates", "history_longer_than_256",
            "misaligned_f1", "nonfinite_f1", "nonbinary_target", "misaligned_target",
            "feed_without_positive", "duplicate_item_within_feed",
            "invalid_user_embedding_dimension", "invalid_item_id__embedding_idx",
            "unexpected_pos_outside_train", "misaligned_pos",
        ):
            self.assertEqual(report["issues"][issue], 1)
        self.assertLessEqual(len(report["issue_examples"]), 10)

    def test_unlabeled_test_is_valid_and_empty_input_is_json_safe(self):
        result = audit_feeds([feed(target=False)], split="test")
        self.assertEqual(result["issues"], {})
        self.assertIsNone(result["targets"]["positive_fraction"])
        empty = audit_feeds([], split="test")
        self.assertEqual(empty["feeds"], 0)
        self.assertIsNone(empty["candidate_count_per_feed"]["mean"])
        self.assertIsNone(empty["missing_embeddings"]["history"]["fraction"])
        json.dumps(empty, allow_nan=False)

    def test_duplicate_and_missing_feed_ids_do_not_get_conflated(self):
        missing = feed(feed_id=None)
        result = audit_feeds([feed(), feed(), missing])
        self.assertEqual(result["issues"]["duplicate_feed_rows"], 1)
        self.assertEqual(result["issues"]["missing_feed_id"], 1)


class AuditDatasetTest(unittest.TestCase):
    def test_exact_cross_split_overlap_and_prefix_scope(self):
        examples = {
            "train": [feed(feed_id=0, user_id=1, items=[0, 1, 2, 3, 4], history=[9])],
            "val": [feed(feed_id=5, user_id=1, items=[0, 4, 5, 6, 7], history=[10, 9])],
            "test": [feed(feed_id=6, user_id=2, items=[11, 12, 13, 14, 15], history=[], target=False)],
        }
        called = []

        def iter_feeds(root, split, max_feeds=None):
            called.append((str(root), split, max_feeds))
            yield from examples[split][:max_feeds]

        module = ModuleType("avito_recsys.data")
        module.iter_feeds = iter_feeds
        with patch.dict(sys.modules, {"avito_recsys.data": module}):
            report = audit_dataset("unused", max_feeds=1)
        self.assertEqual(len(called), 3)
        self.assertTrue(report["scope"]["prefix_sample"])
        self.assertEqual(report["overlaps"]["train__val"], {
            "users": 1, "candidate_items": 1, "items_including_history": 2, "feed_ids": 0,
        })
        self.assertEqual(report["overlaps"]["train__test"]["users"], 0)
        json.dumps(report, allow_nan=False)

    def test_reject_duplicate_splits_and_nonpositive_limit(self):
        module = ModuleType("avito_recsys.data")
        module.iter_feeds = lambda *args, **kwargs: iter(())
        with patch.dict(sys.modules, {"avito_recsys.data": module}):
            with self.assertRaises(ValueError):
                audit_dataset("unused", splits=("train", "train"))
            with self.assertRaises(ValueError):
                audit_dataset("unused", max_feeds=0)


if __name__ == "__main__":
    unittest.main()
