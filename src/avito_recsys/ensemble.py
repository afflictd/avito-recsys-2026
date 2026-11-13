"""Strict keyed blends using scores or scale-independent within-feed ranks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import polars as pl

from avito_recsys.metrics import KEYS, validate_predictions


def blend_predictions(
    frames: Iterable[pl.DataFrame], weights=None, method: str = "rank"
) -> pl.DataFrame:
    """Blend aligned predictions, preserving the first frame's candidate order.

    ``rank`` maps scores to [0,1] independently within every feed using average
    ties: (rank-1)/(candidate_count-1), with singleton feeds assigned 0.5. This
    avoids assuming score comparability across models or across feeds. ``score``
    directly averages scores and assumes their model scales are appropriate.

    Weights must be finite, nonnegative, and have positive sum. Exact key
    coverage is required even for models with zero weight.
    """
    if method not in {"rank", "score"}:
        raise ValueError("Blend method must be 'rank' or 'score'")
    predictions = [validate_predictions(frame) for frame in frames]
    if not predictions:
        raise ValueError("At least one prediction frame is required")
    if weights is None:
        normalized = np.full(len(predictions), 1.0 / len(predictions), dtype=np.float64)
    else:
        try:
            normalized = np.asarray(weights, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError("Weights must be numeric") from exc
        if normalized.ndim != 1 or len(normalized) != len(predictions):
            raise ValueError("Weights must have one entry per prediction frame")
        if not np.isfinite(normalized).all() or np.any(normalized < 0) or not np.any(normalized > 0):
            raise ValueError("Weights must be finite, nonnegative, and have positive sum")
        normalized = normalized / normalized.max()
        normalized = normalized / normalized.sum()

    reference = predictions[0].select(KEYS).with_row_index("_row")
    result_scores = np.zeros(reference.height, dtype=np.float64)
    for frame, weight in zip(predictions, normalized, strict=True):
        if frame.height != reference.height:
            raise ValueError("All prediction frames must have exactly matching keys")
        aligned = reference.join(frame, on=KEYS, how="left", validate="1:1").sort("_row")
        if aligned["score"].null_count():
            raise ValueError("All prediction frames must have exactly matching keys")
        if method == "rank":
            aligned = aligned.with_columns(
                pl.when(pl.len().over("feed_id") > 1)
                .then(
                    (pl.col("score").rank(method="average").over("feed_id") - 1)
                    / (pl.len().over("feed_id") - 1)
                )
                .otherwise(0.5)
                .alias("score")
            )
        result_scores += aligned["score"].to_numpy() * weight
    return validate_predictions(reference.drop("_row").with_columns(pl.Series("score", result_scores)))
