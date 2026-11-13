"""Streaming dataset inspection with exact, disk-backed ID accounting.

No model framework or Parquet dependency is imported until ``audit_dataset`` runs.
SQLite bounds the ID working set in RAM; its temporary disk usage grows with the
number of distinct identifiers. At most one feed is inspected in Python at a time.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
import math
from pathlib import Path
import sqlite3
import tempfile
from typing import Iterable, Iterator, Mapping, Sequence


CANDIDATE_FIELDS = (
    "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"
)
HISTORY_FIELDS = (
    "history__category_id", "history__event_type", "history__event_source",
    "history__item_id__embedding_idx",
)


class _Summary:
    def __init__(self) -> None:
        self.count = self.total = 0
        self.minimum = self.maximum = None

    def add(self, value: int) -> None:
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def report(self) -> dict:
        return {
            "count": self.count, "sum": self.total,
            "min": self.minimum, "max": self.maximum,
            "mean": self.total / self.count if self.count else None,
        }


class _IdTracker:
    """Exact distinct counts using a small SQLite page cache, backed by disk."""

    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA cache_size = -2048")
        self.connection.execute("PRAGMA temp_store = FILE")
        self.connection.execute(
            "CREATE TABLE ids (split TEXT, kind TEXT, value INTEGER, "
            "PRIMARY KEY(split,kind,value)) WITHOUT ROWID"
        )
        self.calls = 0

    def add(self, split: str, kind: str, values: Iterable[int]) -> None:
        self.connection.executemany(
            "INSERT OR IGNORE INTO ids VALUES (?,?,?)",
            ((split, kind, int(value)) for value in values if int(value) > 0),
        )
        self.calls += 1
        if self.calls % 5000 == 0:
            self.connection.commit()

    def count(self, split: str, kind: str) -> int:
        return self.connection.execute(
            "SELECT COUNT(*) FROM ids WHERE split=? AND kind=?", (split, kind)
        ).fetchone()[0]

    def overlap(self, first: str, second: str, kind: str) -> int:
        return self.connection.execute(
            "SELECT COUNT(*) FROM ids a JOIN ids b ON a.value=b.value "
            "AND a.kind=b.kind WHERE a.split=? AND b.split=? AND a.kind=?",
            (first, second, kind),
        ).fetchone()[0]

    def close(self) -> None:
        self.connection.close()


@contextmanager
def _temporary_tracker() -> Iterator[_IdTracker]:
    with tempfile.TemporaryDirectory(prefix="avito-audit-") as directory:
        tracker = _IdTracker(Path(directory) / "ids.sqlite")
        try:
            yield tracker
        finally:
            tracker.close()


def _rate(missing: int, total: int) -> dict:
    return {"count": missing, "total": total, "fraction": missing / total if total else None}


def _utc(timestamp: int | None) -> str | None:
    if timestamp is None:
        return None
    try:
        return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _audit_feeds(feeds: Iterable[Mapping], split: str, tracker: _IdTracker) -> dict:
    lengths, histories, positives = _Summary(), _Summary(), _Summary()
    timestamps = _Summary()
    issues: dict[str, int] = {}
    examples: list[dict] = []
    counts = {
        "empty_histories": 0, "feeds_without_positives": 0,
        "labeled_candidates": 0, "positive_candidates": 0,
        "candidate_embedding_missing": 0, "history_embedding_missing": 0,
        "candidate_embedding_indices": 0, "history_embedding_indices": 0,
        "unknown_users": 0, "unknown_candidate_ids": 0, "unknown_history_ids": 0,
        "unknown_candidate_categories": 0, "unknown_history_categories": 0,
        "history_categories": 0,
    }

    def issue(code: str, feed_id: object) -> None:
        issues[code] = issues.get(code, 0) + 1
        if len(examples) < 10:
            # Normalize scalar IDs for JSON (e.g. numpy.int32 -> int).
            examples.append({"issue": code, "feed_id": None if feed_id is None else int(feed_id)})

    for feed in feeds:
        feed_id = feed.get("feed_id")
        candidate_ids = feed.get("item_id")
        history_ids = feed.get("history__item_id")
        if candidate_ids is None:
            issue("missing_item_id", feed_id)
            candidate_ids = []
        if history_ids is None:
            issue("missing_history__item_id", feed_id)
            history_ids = []
        candidate_count, history_count = len(candidate_ids), len(history_ids)
        lengths.add(candidate_count)
        histories.add(history_count)
        if candidate_count < 5:
            issue("fewer_than_five_candidates", feed_id)
        if history_count > 256:
            issue("history_longer_than_256", feed_id)
        counts["empty_histories"] += history_count == 0

        for field, expected in (
            *((name, candidate_count) for name in CANDIDATE_FIELDS),
            *((name, history_count) for name in HISTORY_FIELDS),
        ):
            values = feed.get(field)
            if values is None:
                issue(f"missing_{field}", feed_id)
            elif len(values) != expected:
                issue(f"misaligned_{field}", feed_id)
        if len(set(candidate_ids)) != candidate_count:
            issue("duplicate_item_within_feed", feed_id)

        user_id = feed.get("user_id", 0)
        user_id = 0 if user_id is None else int(user_id)
        counts["unknown_users"] += user_id == 0
        if user_id < 0:
            issue("negative_user_id", feed_id)
        for field, values, kind, missing_counter in (
            ("item_id", candidate_ids, "candidate_item", "unknown_candidate_ids"),
            ("history__item_id", history_ids, "history_item", "unknown_history_ids"),
        ):
            known_ids = [int(value) for value in values if value is not None]
            counts[missing_counter] += sum(value is None or int(value) == 0 for value in values)
            if any(value < 0 for value in known_ids):
                issue(f"negative_{field}", feed_id)
            tracker.add(split, kind, known_ids)
            tracker.add(split, "item", known_ids)
        tracker.add(split, "user", [user_id])
        if feed_id is None:
            issue("missing_feed_id", feed_id)
        elif int(feed_id) < 0:
            issue("negative_feed_id", feed_id)
        else:
            # Unlike object IDs, feed ID zero is not documented as missing.
            tracker.connection.execute(
                "INSERT OR IGNORE INTO ids VALUES (?,?,?)", (split, "feed", int(feed_id))
            )

        timestamp = feed.get("timestamp")
        if timestamp is None:
            issue("missing_timestamp", feed_id)
        else:
            timestamps.add(int(timestamp))
            if _utc(int(timestamp)) is None:
                issue("invalid_timestamp", feed_id)

        user_embedding = feed.get("user_embedding")
        if user_embedding is None or len(user_embedding) != 128:
            issue("invalid_user_embedding_dimension", feed_id)
        for prefix, field in (
            ("candidate", "item_id__embedding_idx"),
            ("history", "history__item_id__embedding_idx"),
        ):
            values = feed.get(field)
            if values is not None:
                counts[f"{prefix}_embedding_indices"] += len(values)
                counts[f"{prefix}_embedding_missing"] += sum(value == -1 for value in values)
                if any(value is None or int(value) < -1 for value in values):
                    issue(f"invalid_{field}", feed_id)

        for field, counter in (
            ("category_id", "unknown_candidate_categories"),
            ("history__category_id", "unknown_history_categories"),
        ):
            values = feed.get(field)
            if values is not None:
                counts[counter] += sum(value is None or value == 0 for value in values)
                if field.startswith("history"):
                    counts["history_categories"] += len(values)
        for field in ("f1", "f2", "f3", "f4", "f5"):
            values = feed.get(field)
            if values is not None and any(value is None or not math.isfinite(float(value)) for value in values):
                issue(f"nonfinite_{field}", feed_id)

        target = feed.get("target")
        if target is None:
            if split in ("train", "val"):
                issue("missing_target", feed_id)
        else:
            if split == "test":
                issue("unexpected_target_in_test", feed_id)
            if len(target) != candidate_count:
                issue("misaligned_target", feed_id)
            if any(value not in (0, 1) for value in target):
                issue("nonbinary_target", feed_id)
            total = sum(value == 1 for value in target)
            positives.add(total)
            counts["positive_candidates"] += total
            counts["labeled_candidates"] += len(target)
            counts["feeds_without_positives"] += total == 0
            if total == 0:
                issue("feed_without_positive", feed_id)
        if "pos" in feed:
            if split != "train":
                issue("unexpected_pos_outside_train", feed_id)
            if feed["pos"] is None or len(feed["pos"]) != candidate_count:
                issue("misaligned_pos", feed_id)

    unique = {kind: tracker.count(split, kind) for kind in (
        "feed", "user", "candidate_item", "history_item", "item"
    )}
    # Missing/invalid feed IDs can also cause this discrepancy; don't label all
    # missing identifiers as duplicates.
    valid_feed_rows = lengths.count - issues.get("missing_feed_id", 0) - issues.get("negative_feed_id", 0)
    duplicate_feeds = valid_feed_rows - unique["feed"]
    if duplicate_feeds:
        issues["duplicate_feed_rows"] = duplicate_feeds
    return {
        "split": split,
        "feeds": lengths.count,
        "candidates": lengths.total,
        "history_events": histories.total,
        "candidate_count_per_feed": lengths.report(),
        "history_length": histories.report(),
        "positives_per_labeled_feed": positives.report(),
        "targets": {
            "labeled_candidates": counts["labeled_candidates"],
            "positive_candidates": counts["positive_candidates"],
            "positive_fraction": counts["positive_candidates"] / counts["labeled_candidates"]
            if counts["labeled_candidates"] else None,
            "feeds_without_positives": counts["feeds_without_positives"],
        },
        "empty_histories": counts["empty_histories"],
        "missing_embeddings": {
            "candidates": _rate(counts["candidate_embedding_missing"], counts["candidate_embedding_indices"]),
            "history": _rate(counts["history_embedding_missing"], counts["history_embedding_indices"]),
        },
        "unknown_ids": {
            "users": _rate(counts["unknown_users"], lengths.count),
            "candidates": _rate(counts["unknown_candidate_ids"], lengths.total),
            "history": _rate(counts["unknown_history_ids"], histories.total),
        },
        "unknown_categories": {
            "candidates": _rate(counts["unknown_candidate_categories"], lengths.total),
            "history": _rate(counts["unknown_history_categories"], counts["history_categories"]),
        },
        "timestamps": {
            "observed": timestamps.count,
            "min": timestamps.minimum, "max": timestamps.maximum,
            "min_utc": _utc(timestamps.minimum), "max_utc": _utc(timestamps.maximum),
        },
        "distinct_ids": unique,
        "issues": issues,
        "issue_examples": examples,
    }


def audit_feeds(feeds: Iterable[Mapping], split: str = "train") -> dict:
    """Inspect one feed iterator once; return a JSON-serializable report.

    Unknown object ID zero is excluded from distinct counts; feed ID zero counts.
    This verifies structure, not embedding bounds or historical chronology: the
    published history fields do not contain event timestamps.
    """
    with _temporary_tracker() as tracker:
        return _audit_feeds(feeds, split, tracker)


def audit_dataset(
    data_root: Path | str,
    splits: Sequence[str] = ("train", "val", "test"),
    max_feeds: int | None = None,
) -> dict:
    """Audit Parquet splits and compute exact cross-split identifier overlap.

    ``max_feeds`` limits each split independently; overlap is then exact only for
    the inspected prefixes. Full data is never downloaded by this function.
    """
    from .data import iter_feeds

    splits = tuple(splits)
    if len(splits) != len(set(splits)):
        raise ValueError("Each split must be supplied once")
    if max_feeds is not None and max_feeds <= 0:
        raise ValueError("max_feeds must be positive or None")
    with _temporary_tracker() as tracker:
        reports = {
            split: _audit_feeds(iter_feeds(data_root, split, max_feeds=max_feeds), split, tracker)
            for split in splits
        }
        overlaps = {
            f"{first}__{second}": {
                "users": tracker.overlap(first, second, "user"),
                "candidate_items": tracker.overlap(first, second, "candidate_item"),
                "items_including_history": tracker.overlap(first, second, "item"),
                "feed_ids": tracker.overlap(first, second, "feed"),
            }
            for first, second in combinations(splits, 2)
        }
    return {
        "schema_version": 1,
        "scope": {"max_feeds_per_split": max_feeds, "prefix_sample": max_feeds is not None},
        "splits": reports,
        "overlaps": overlaps,
        "id_accounting": "exact SQLite distinct counts for inspected rows; unknown object IDs excluded",
    }
