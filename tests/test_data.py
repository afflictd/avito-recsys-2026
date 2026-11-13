"""Shared-reader filesystem checks with tiny synthetic Parquet and int8 tables."""

import copy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from avito_recsys.data import EmbeddingStore, flatten_candidates, iter_feeds, validate_feed


def sample_feed(feed_id=1):
    return {
        "feed_id": feed_id, "user_id": 20, "timestamp": 1788652800 + feed_id,
        "item_id": [7, 8], "category_id": [2, 3],
        **{f"f{i}": [0.25, 0.75] for i in range(1, 6)},
        "item_id__embedding_idx": [0, -1], "target": [0, 1],
        "user_embedding": [1] * 128,
        "history__item_id": [9], "history__category_id": [4],
        "history__event_type": [1], "history__event_source": [2],
        "history__item_id__embedding_idx": [1],
    }


class FeedValidationTest(unittest.TestCase):
    def test_valid_feed_history_does_not_need_candidate_length(self):
        validate_feed(sample_feed())

    def test_misaligned_or_invalid_feed_is_rejected(self):
        updates = (
            {"category_id": [1]}, {"f4": [1]}, {"target": [1]},
            {"target": [0, 2]}, {"item_id": [7, 7]},
            {"user_embedding": [1] * 127}, {"history__event_source": []},
            {"pos": [1]}, {"f1": None}, {"feed_id": None},
        )
        for update in updates:
            with self.subTest(update=update):
                value = sample_feed()
                value.update(update)
                with self.assertRaises(ValueError):
                    validate_feed(value)

    def test_history_limit_and_missing_history_field(self):
        value = sample_feed()
        for name in tuple(value):
            if name.startswith("history__"):
                value[name] = [1] * 257
        with self.assertRaises(ValueError):
            validate_feed(value)
        value = sample_feed()
        del value["history__category_id"]
        with self.assertRaises(ValueError):
            validate_feed(value)

    def test_absent_history_for_fixture_and_limits(self):
        value = {key: value for key, value in sample_feed().items() if not key.startswith("history__")}
        validate_feed(value)
        self.assertEqual(list(iter_feeds("does-not-exist", "train", max_feeds=0)), [])
        for limit in (-1,):
            with self.assertRaises(ValueError):
                list(iter_feeds("unused", "train", max_feeds=limit))
        for limit in (1.0, "2", True):
            with self.assertRaises(TypeError):
                list(iter_feeds("unused", "train", max_feeds=limit))
        with self.assertRaises(ValueError):
            list(iter_feeds("unused", "../../tmp", 0))


@unittest.skipUnless(find_spec("pyarrow"), "PyArrow not installed")
class ParquetReaderTest(unittest.TestCase):
    def test_sorted_shards_original_rows_limits_and_complete_feeds(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "train" / "impressions"
            folder.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([sample_feed(2)]), folder / "part-z.parquet")
            pq.write_table(pa.Table.from_pylist([sample_feed(9), sample_feed(1)]), folder / "part-a.parquet")
            (folder / "_SUCCESS").touch()
            self.assertEqual([row["feed_id"] for row in iter_feeds(directory, "train")], [9, 1, 2])
            rows = list(iter_feeds(directory, "train", max_feeds=2))
            self.assertEqual([row["feed_id"] for row in rows], [9, 1])
            self.assertEqual(rows[0]["item_id"], [7, 8])
            self.assertEqual(rows[0]["history__item_id"], [9])

    def test_more_than_one_batch_and_invalid_shard(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "val" / "impressions"
            folder.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([sample_feed(i) for i in range(130)]), folder / "part-0.parquet")
            self.assertEqual(len(list(iter_feeds(directory, "val", max_feeds=66))), 66)
            broken = sample_feed()
            broken["target"] = [1, 9]
            pq.write_table(pa.Table.from_pylist([broken]), folder / "part-0.parquet")
            with self.assertRaisesRegex(ValueError, "binary"):
                list(iter_feeds(directory, "val"))

    def test_missing_shards_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                list(iter_feeds(directory, "test"))


class EmbeddingStoreTest(unittest.TestCase):
    def write_table(self, root, matrix=None, **metadata_updates):
        matrix = np.arange(384, dtype=np.int16).reshape(3, 128).astype(np.int8) if matrix is None else matrix
        directory = Path(root) / "train" / "item_embeddings"
        directory.mkdir(parents=True, exist_ok=True)
        matrix.tofile(directory / "data.memmap")
        metadata = {"dtype": "int8", "shape": list(matrix.shape), "order": "C"}
        metadata.update(metadata_updates)
        (directory / "data.meta").write_text(json.dumps(metadata))
        return matrix, directory

    def test_lookup_missing_float32_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            matrix, _ = self.write_table(directory)
            with EmbeddingStore(directory, "train") as store:
                result = store.lookup([2, -1, 0])
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result[0], matrix[2].astype(np.float32))
                np.testing.assert_array_equal(result[1], np.zeros(128))
                np.testing.assert_array_equal(result[2], matrix[0].astype(np.float32))
                self.assertEqual(store.lookup([]).shape, (0, 128))
                self.assertEqual(store.lookup(np.array([], dtype=float)).dtype, np.float32)
                self.assertEqual(store.lookup(iter([0])).shape, (1, 128))
            with self.assertRaisesRegex(ValueError, "closed"):
                store.lookup([0])

    def test_illegal_indices_do_not_wrap(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_table(directory)
            with EmbeddingStore(directory, "train") as store:
                for indices in ([-2], [3], np.array([2**64 - 1], dtype=np.uint64)):
                    with self.subTest(indices=indices), self.assertRaises(IndexError):
                        store.lookup(indices)
                for indices in ([0.5], [True]):
                    with self.assertRaises(TypeError):
                        store.lookup(indices)
                with self.assertRaises(ValueError):
                    store.lookup([[0]])

    def test_metadata_and_file_size_validation(self):
        for update in (
            {"dtype": "float32"}, {"order": "F"}, {"shape": [3, 64]},
            {"shape": [-1, 128]}, {"shape": [3.0, 128]}, {"shape": [True, 128]},
        ):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as directory:
                self.write_table(directory, **update)
                with self.assertRaises(ValueError):
                    EmbeddingStore(directory, "train")
        with tempfile.TemporaryDirectory() as directory:
            _, folder = self.write_table(directory)
            with (folder / "data.memmap").open("ab") as stream:
                stream.write(b"extra")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                EmbeddingStore(directory, "train")

    def test_zero_rows_support_missing_embeddings(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_table(directory, matrix=np.empty((0, 128), dtype=np.int8))
            with EmbeddingStore(directory, "train") as store:
                np.testing.assert_array_equal(store.lookup([-1]), np.zeros((1, 128)))
                with self.assertRaises(IndexError):
                    store.lookup([0])


@unittest.skipUnless(find_spec("polars"), "Polars not installed")
class FlattenTest(unittest.TestCase):
    def test_joint_candidate_order_and_optional_scalars(self):
        import polars as pl

        first, second = sample_feed(9), sample_feed(1)
        second["item_id"] = [8, 7]
        before = copy.deepcopy([first, second])
        result = flatten_candidates(iter([first, second]))
        self.assertEqual(result["feed_id"].to_list(), [9, 9, 1, 1])
        self.assertEqual(result["item_id"].to_list(), [7, 8, 8, 7])
        self.assertEqual(result["target"].to_list(), [0, 1, 0, 1])
        self.assertEqual(result["user_id"].to_list(), [20] * 4)
        self.assertEqual(result.schema["f1"], pl.Float32)
        self.assertEqual(result.schema["feed_id"], pl.Int32)
        self.assertFalse(any(name.startswith("history__") for name in result.columns))
        self.assertNotIn("user_embedding", result.columns)
        self.assertEqual([first, second], before)

    def test_empty_unlabeled_and_mixed_label_behavior(self):
        self.assertEqual(flatten_candidates([]).height, 0)
        unlabeled = sample_feed()
        del unlabeled["target"]
        self.assertNotIn("target", flatten_candidates([unlabeled]).columns)
        with self.assertRaisesRegex(ValueError, "target"):
            flatten_candidates([sample_feed(), unlabeled])


if __name__ == "__main__":
    unittest.main()
