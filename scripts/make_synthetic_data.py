#!/usr/bin/env python3
"""Create a tiny, explicitly synthetic competition-shaped dataset for smoke tests.

This fixture is for checking pipelines, never for estimating competition quality.
Existing output roots are rejected even if they are empty.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


def make_synthetic_data(output: str | Path, seed: int = 42) -> dict:
    """Write 6 train/3 val/2 test feeds and a test-key submission template."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    dimension, item_count = 128, 32
    # Item IDs are global, while shuffled embedding row numbers differ per split.
    global_vectors = rng.integers(-100, 101, size=(item_count, dimension), dtype=np.int16).astype(np.int8)
    global_vectors[0] = 0
    user_vectors = rng.integers(-80, 81, size=(4, dimension), dtype=np.int16).astype(np.int8)
    user_vectors[0] = 0
    splits = (("train", 6, 1, 6), ("val", 3, 101, 22), ("test", 2, 201, 26))
    template_rows, split_report = [], {}
    base_schema = {
        "feed_id": pa.int32(), "timestamp": pa.int32(), "user_id": pa.int32(),
        "category_id": pa.list_(pa.int8()),
        **{f"f{i}": pa.list_(pa.float32()) for i in range(1, 6)},
        "item_id__embedding_idx": pa.list_(pa.int32()), "item_id": pa.list_(pa.int32()),
        "user_embedding": pa.list_(pa.int8()),
        "history__item_id": pa.list_(pa.int32()),
        "history__category_id": pa.list_(pa.int8()),
        "history__event_type": pa.list_(pa.int8()),
        "history__event_source": pa.list_(pa.int8()),
        "history__item_id__embedding_idx": pa.list_(pa.int32()),
    }

    def category(item_id):
        return 0 if item_id == 0 or item_id % 11 == 0 else item_id % 4 + 1

    for split_index, (split, count, first_feed, day) in enumerate(splits):
        embedding_dir = root / split / "item_embeddings"
        impression_dir = root / split / "impressions"
        embedding_dir.mkdir(parents=True)
        impression_dir.mkdir()
        # Rotate the random permutation to ensure all three index tables differ.
        row_to_item = np.roll(rng.permutation(item_count), split_index)
        item_to_row = np.argsort(row_to_item)
        matrix = np.memmap(embedding_dir / "data.memmap", dtype="int8", mode="w+", shape=(item_count, dimension), order="C")
        matrix[:] = global_vectors[row_to_item]
        matrix.flush()
        del matrix
        (embedding_dir / "data.meta").write_text(json.dumps({
            "dtype": "int8", "shape": [item_count, dimension], "order": "C",
        }) + "\n")
        rows = []
        for index in range(count):
            size = 5 + index % 3
            candidates = ((np.arange(size) + index * 3) % (item_count - 1) + 1).tolist()
            if split != "train":
                candidates = np.asarray(candidates)[rng.permutation(size)].tolist()
            numeric = rng.random((size, 5)).astype(np.float32)
            target = (numeric[:, 0] > 0.55).astype(np.int8)
            target[0], target[-1] = 1, 0
            history_length = (0, 3, 7, 1, 5, 9)[index]
            history = [candidates[i % size] if i % 2 == 0 else (index + i + 9) % 31 + 1 for i in range(history_length)]
            if history_length > 2:
                history[-1] = 0
            candidate_indices = [int(item_to_row[item]) for item in candidates]
            candidate_indices[-1] = -1
            history_indices = [int(item_to_row[item]) if item and i % 3 else -1 for i, item in enumerate(history)]
            user_id = index % 3 + 1
            feed = {
                "feed_id": first_feed + index,
                "timestamp": int(datetime(2026, 9, day, tzinfo=timezone.utc).timestamp()) + index * 3600,
                "user_id": user_id, "category_id": [category(item) for item in candidates],
                **{f"f{i + 1}": numeric[:, i].tolist() for i in range(5)},
                "item_id__embedding_idx": candidate_indices, "item_id": candidates,
                "user_embedding": user_vectors[user_id].tolist(),
                "history__item_id": history,
                "history__category_id": [category(item) for item in history],
                "history__event_type": [i % 4 for i in range(history_length)],
                "history__event_source": [i % 3 for i in range(history_length)],
                "history__item_id__embedding_idx": history_indices,
            }
            if split != "test":
                feed["target"] = target.tolist()
            if split == "train":
                feed["pos"] = (np.arange(size) * 2).tolist()
            rows.append(feed)
            if split == "test":
                template_rows.extend({"feed_id": feed["feed_id"], "item_id": item, "score": 0.0} for item in candidates)
        schema_fields = dict(base_schema)
        if split != "test":
            schema_fields["target"] = pa.list_(pa.int8())
        if split == "train":
            schema_fields["pos"] = pa.list_(pa.int16())
        schema = pa.schema(schema_fields)
        # Multiple shards exercise file ordering and row streaming, including a
        # shard boundary inside the train and validation samples.
        boundary = max(1, count // 2)
        for part, values in enumerate((rows[:boundary], rows[boundary:])):
            if values:
                pq.write_table(pa.Table.from_pylist(values, schema=schema), impression_dir / f"part-{part:05d}.parquet", compression="zstd")
        (impression_dir / "_SUCCESS").touch()
        split_report[split] = {"feeds": len(rows), "candidates": sum(len(row["item_id"]) for row in rows)}
    submission_schema = pa.schema({"feed_id": pa.int32(), "item_id": pa.int32(), "score": pa.float32()})
    pq.write_table(pa.Table.from_pylist(template_rows, schema=submission_schema), root / "sample_submission.parquet", compression="zstd")
    report = {"synthetic": True, "seed": seed, "splits": split_report}
    (root / "synthetic_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(make_synthetic_data(args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
