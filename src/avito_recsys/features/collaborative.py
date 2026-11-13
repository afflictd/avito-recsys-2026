"""Forward-only response statistics for anonymized users and advertisements.

Training features are computed before labels at the same timestamp are added.
Validation/test features use a frozen state fitted on strictly earlier feeds.
Counts refer to candidate impressions, not distinct feeds or users.
"""

from __future__ import annotations

import itertools
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


TABLES = ("user", "item", "category", "user_item", "user_category")
FEATURE_NAMES = (
    "collab_global_rate",
    *(f"collab_{table}_{suffix}" for table in TABLES for suffix in
      ("rate", "log_impressions", "log_positives", "seen")),
    "collab_user_item_share",
    "collab_user_category_share",
)


def _integer(value: object, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _columns(feed: dict, labeled: bool = False) -> tuple[int, int, list[int], list[int], list[int]]:
    timestamp = _integer(feed["timestamp"], "timestamp")
    user = _integer(feed["user_id"], "user_id")
    items = [_integer(value, "item_id") for value in feed["item_id"]]
    categories = [_integer(value, "category_id") for value in feed["category_id"]]
    if user < 0 or any(value < 0 for value in items):
        raise ValueError("User and item IDs must be nonnegative; zero is the unknown ID")
    # Categories are signed int8 codes; every nonzero value, including a negative
    # code, denotes a known category. They do not share the positive-only ID space.
    if len(items) != len(categories):
        raise ValueError("item_id and category_id must have the same length")
    targets = []
    if labeled:
        targets = [_integer(value, "target") for value in feed["target"]]
        if len(targets) != len(items) or any(value not in (0, 1) for value in targets):
            raise ValueError("target must contain one binary integer per candidate")
    return timestamp, user, items, categories, targets


def _keys(user: int, item: int, category: int) -> dict[str, tuple[int, ...] | None]:
    return {
        "user": (user,) if user else None,
        "item": (item,) if item else None,
        "category": (category,) if category else None,
        "user_item": (user, item) if user and item else None,
        "user_category": (user, category) if user and category else None,
    }


class TemporalStatistics:
    """Smoothed response counts with an explicit training cutoff.

    Input training feeds must be globally ordered by ``timestamp`` across all files.
    ``max_keys_per_table`` bounds retained entities in each of five count tables;
    new keys after the cap are treated as unseen, while existing keys keep updating.
    ``max_tied_feeds`` limits memory consumed by buffering a timestamp group. It
    raises on overflow rather than silently allowing same-timestamp leakage.
    """

    def __init__(
        self,
        prior_strength: float = 20.0,
        base_rate: float = 0.5,
        max_keys_per_table: int | None = None,
        max_tied_feeds: int = 100_000,
    ):
        if not math.isfinite(prior_strength) or prior_strength <= 0:
            raise ValueError("prior_strength must be finite and positive")
        if not math.isfinite(base_rate) or not 0 <= base_rate <= 1:
            raise ValueError("base_rate must be in [0, 1]")
        if max_keys_per_table is not None and (
            not isinstance(max_keys_per_table, int) or max_keys_per_table <= 0
        ):
            raise ValueError("max_keys_per_table must be a positive integer or None")
        if not isinstance(max_tied_feeds, int) or max_tied_feeds <= 0:
            raise ValueError("max_tied_feeds must be a positive integer")
        self.prior_strength = float(prior_strength)
        self.base_rate = float(base_rate)
        self.max_keys_per_table = max_keys_per_table
        self.max_tied_feeds = max_tied_feeds
        self.tables: dict[str, dict[tuple[int, ...], list[int]]] = {name: {} for name in TABLES}
        self.dropped_new_key_updates = {name: 0 for name in TABLES}
        self.impressions = 0
        self.positives = 0
        self.training_feeds = 0
        self.cutoff_timestamp: int | None = None

    @property
    def global_rate(self) -> float:
        return (self.positives + self.prior_strength * self.base_rate) / (
            self.impressions + self.prior_strength
        )

    def _features(self, feed: dict) -> dict[str, np.ndarray]:
        _, user, items, categories, _ = _columns(feed)
        result = {name: np.zeros(len(items), dtype=np.float32) for name in FEATURE_NAMES}
        global_rate = self.global_rate
        result["collab_global_rate"].fill(global_rate)
        for index, (item, category) in enumerate(zip(items, categories, strict=True)):
            counts: dict[str, int] = {}
            for table, key in _keys(user, item, category).items():
                impressions, positives = self.tables[table].get(key, (0, 0))
                counts[table] = impressions
                prefix = f"collab_{table}_"
                result[prefix + "rate"][index] = (
                    positives + self.prior_strength * global_rate
                ) / (impressions + self.prior_strength)
                result[prefix + "log_impressions"][index] = math.log1p(impressions)
                result[prefix + "log_positives"][index] = math.log1p(positives)
                result[prefix + "seen"][index] = impressions > 0
            if counts["user"]:
                result["collab_user_item_share"][index] = counts["user_item"] / counts["user"]
                result["collab_user_category_share"][index] = counts["user_category"] / counts["user"]
        return result

    def transform_feed(self, feed: dict) -> dict[str, np.ndarray]:
        """Score one later feed without reading its labels or modifying state."""
        timestamp, *_ = _columns(feed)
        if self.cutoff_timestamp is not None and timestamp <= self.cutoff_timestamp:
            raise ValueError(
                f"Inference timestamp {timestamp} must be strictly after fitted cutoff "
                f"{self.cutoff_timestamp}; use iter_training_features for training rows"
            )
        return self._features(feed)

    def _update(self, feed: dict) -> None:
        _, user, items, categories, targets = _columns(feed, labeled=True)
        self.training_feeds += 1
        self.impressions += len(items)
        self.positives += sum(targets)
        for item, category, target in zip(items, categories, targets, strict=True):
            for table, key in _keys(user, item, category).items():
                if key is None:
                    continue
                count_table = self.tables[table]
                if key not in count_table:
                    if self.max_keys_per_table is not None and len(count_table) >= self.max_keys_per_table:
                        self.dropped_new_key_updates[table] += 1
                        continue
                    count_table[key] = [0, 0]
                count_table[key][0] += 1
                count_table[key][1] += target

    def iter_training_features(self, feeds: Iterable[dict]) -> Iterator[tuple[dict, dict[str, np.ndarray]]]:
        """Yield ``(feed, features)`` from a globally chronological labeled stream.

        Every timestamp group's features use only preceding timestamps. The group
        is committed before yielding its rows. Fully consume the iterator to fit
        all input feeds. A subsequent call must start strictly after the cutoff.
        """
        previous_timestamp = self.cutoff_timestamp
        for raw_timestamp, group in itertools.groupby(feeds, key=lambda feed: feed["timestamp"]):
            timestamp = _integer(raw_timestamp, "timestamp")
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise ValueError("Training feeds must be globally ordered; new timestamp groups must increase")
            buffered = []
            for feed in group:
                _columns(feed, labeled=True)
                if len(buffered) >= self.max_tied_feeds:
                    raise ValueError("Timestamp group exceeds max_tied_feeds; increase its explicit memory budget")
                buffered.append(feed)
            features = [self._features(feed) for feed in buffered]
            for feed in buffered:
                self._update(feed)
            self.cutoff_timestamp = previous_timestamp = timestamp
            yield from zip(buffered, features, strict=True)

    def fit(self, feeds: Iterable[dict]) -> "TemporalStatistics":
        """Accumulate strictly chronological labeled feeds; discard training features."""
        for _ in self.iter_training_features(feeds):
            pass
        return self

    def metadata(self) -> dict:
        return {
            "format_version": 1,
            "feature_names": list(FEATURE_NAMES),
            "prior_strength": self.prior_strength,
            "base_rate": self.base_rate,
            "max_keys_per_table": self.max_keys_per_table,
            "max_tied_feeds": self.max_tied_feeds,
            "cutoff_timestamp": self.cutoff_timestamp,
            "training_feeds": self.training_feeds,
            "impressions": self.impressions,
            "positives": self.positives,
            "table_keys": {table: len(values) for table, values in self.tables.items()},
            "dropped_new_key_updates": dict(self.dropped_new_key_updates),
        }

    def save(self, path: str | Path) -> None:
        """Persist counts, exact cutoff, smoothing parameters and feature schema as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.metadata()
        payload["tables"] = {
            table: [[list(key), *counts] for key, counts in sorted(values.items())]
            for table, values in self.tables.items()
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TemporalStatistics":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != 1 or payload.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("Unsupported collaborative state format or feature schema")
        state = cls(**{name: payload[name] for name in
                       ("prior_strength", "base_rate", "max_keys_per_table", "max_tied_feeds")})
        for field in ("training_feeds", "impressions", "positives"):
            value = _integer(payload[field], field)
            if value < 0:
                raise ValueError(f"{field} cannot be negative")
            setattr(state, field, value)
        if state.positives > state.impressions:
            raise ValueError("State positives cannot exceed impressions")
        cutoff = payload["cutoff_timestamp"]
        state.cutoff_timestamp = None if cutoff is None else _integer(cutoff, "cutoff_timestamp")
        for table in TABLES:
            arity = 2 if table.startswith("user_") else 1
            for key, impressions, positives in payload["tables"][table]:
                key = tuple(_integer(value, "entity key") for value in key)
                impressions = _integer(impressions, "table impressions")
                positives = _integer(positives, "table positives")
                if len(key) != arity:
                    raise ValueError("Invalid collaborative entity key arity")
                if table == "category":
                    valid_key = key[0] != 0
                elif table == "user_category":
                    valid_key = key[0] > 0 and key[1] != 0
                else:
                    valid_key = all(value > 0 for value in key)
                if (not valid_key or
                        not 0 <= positives <= impressions or impressions == 0 or key in state.tables[table]):
                    raise ValueError("Invalid or duplicate collaborative entity count")
                state.tables[table][key] = [impressions, positives]
            if state.max_keys_per_table is not None and len(state.tables[table]) > state.max_keys_per_table:
                raise ValueError("Stored table exceeds max_keys_per_table")
            dropped = _integer(payload["dropped_new_key_updates"][table], "dropped_new_key_updates")
            if dropped < 0:
                raise ValueError("Dropped updates cannot be negative")
            state.dropped_new_key_updates[table] = dropped
        return state
