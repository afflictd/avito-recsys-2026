"""Strict keyed validation and feed-macro NDCG with pessimistic score ties."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import polars as pl


KEYS = ["feed_id", "item_id"]


def ndcg(targets, scores, cutoff: int | None = None) -> float:
    """Evaluate one nonempty binary-labeled feed, placing negatives first on ties.

    No-positive feeds receive 1. Full-list NDCG and truncated NDCG use their
    corresponding full/truncated ideal DCG, respectively.
    """
    labels = np.asarray(targets)
    values = np.asarray(scores)
    if labels.ndim != 1 or values.ndim != 1 or not len(labels) or labels.shape != values.shape:
        raise ValueError("Targets and scores must be nonempty aligned one-dimensional vectors")
    if labels.dtype.kind not in "biuf" or values.dtype.kind not in "iuf":
        raise ValueError("Targets must be binary numbers and scores must be numeric")
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Targets must be finite binary values (0 or 1)")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite")
    if cutoff is not None and (isinstance(cutoff, bool) or not isinstance(cutoff, Integral) or cutoff <= 0):
        raise ValueError("Cutoff must be a positive integer or None")
    size = len(labels) if cutoff is None else min(int(cutoff), len(labels))
    labels = labels.astype(np.int8)
    values = values.astype(np.float64)
    positives = int(labels.sum(dtype=np.int64))
    if positives == 0:
        return 1.0
    discounts = 1.0 / np.log2(np.arange(size, dtype=np.float64) + 2.0)
    order = np.lexsort((labels, -values))
    actual = float(np.dot(labels[order[:size]], discounts))
    ideal = float(discounts[:min(size, positives)].sum())
    return actual / ideal


def _validate_keys(frame: pl.DataFrame, columns: list[str], name: str) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise ValueError(f"{name} must be a Polars DataFrame")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")
    selected = frame.select(columns)
    if selected.height == 0:
        raise ValueError(f"{name} must be nonempty")
    if any(selected.null_count().row(0)):
        raise ValueError(f"{name} must not contain null values")
    for key in KEYS:
        if not selected.schema[key].is_integer():
            raise ValueError(f"{name} {key} must have integer dtype")
    try:
        selected = selected.with_columns(pl.col(KEYS).cast(pl.Int64, strict=True))
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"{name} keys must fit signed 64-bit integers") from exc
    if selected.select(KEYS).is_duplicated().any():
        raise ValueError(f"{name} must contain unique (feed_id, item_id) pairs")
    return selected


def validate_predictions(predictions: pl.DataFrame) -> pl.DataFrame:
    """Validate predictions and return only Int64 keys and Float64 finite scores.

    Extra columns are ignored. This function does not know which candidate keys
    are expected; evaluation/submission must additionally check exact coverage.
    """
    result = _validate_keys(predictions, [*KEYS, "score"], "Predictions")
    if not result.schema["score"].is_numeric():
        raise ValueError("Prediction scores must have numeric dtype")
    result = result.with_columns(pl.col("score").cast(pl.Float64))
    if not result["score"].is_finite().all():
        raise ValueError("Prediction scores must be finite")
    return result


def evaluate_predictions(predictions: pl.DataFrame, labels: pl.DataFrame) -> dict:
    """Return full/@10/@30 NDCG, averaging complete feeds with equal weights.

    Both inputs must have exactly one row for each identical candidate key pair.
    Extra columns (e.g. source positions) are ignored. Feed/candidate input order
    never affects the metric.
    """
    predicted = validate_predictions(predictions)
    labeled = _validate_keys(labels, [*KEYS, "target"], "Labels")
    if not (labeled.schema["target"].is_numeric() or labeled.schema["target"] == pl.Boolean):
        raise ValueError("Targets must have numeric or boolean binary dtype")
    targets = labeled["target"].cast(pl.Float64).to_numpy()
    if not np.isfinite(targets).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError("Targets must be finite binary values (0 or 1)")
    labeled = labeled.with_columns(pl.col("target").cast(pl.Int8))
    if predicted.height != labeled.height:
        raise ValueError("Prediction and label keys must match exactly")
    joined = labeled.join(predicted, on=KEYS, how="left", validate="1:1")
    if joined["score"].null_count():
        raise ValueError("Prediction and label keys must match exactly")
    totals = np.zeros(3, dtype=np.float64)
    feeds = 0
    for feed in joined.partition_by("feed_id", maintain_order=False):
        targets = feed["target"].to_numpy()
        scores = feed["score"].to_numpy()
        totals += [ndcg(targets, scores, cutoff) for cutoff in (None, 10, 30)]
        feeds += 1
    means = totals / feeds
    return {
        "ndcg": float(means[0]),
        "ndcg_at_10": float(means[1]),
        "ndcg_at_30": float(means[2]),
        "feeds": feeds,
        "rows": joined.height,
    }
