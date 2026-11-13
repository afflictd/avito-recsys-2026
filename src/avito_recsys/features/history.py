"""Candidate-aligned history features with a fixed, target-free schema.

History order is newest first. Recency means event ordinal, never elapsed time.
The event-conditioned subsets use the most recent nonzero type/source code, so
anonymous categorical codes do not create a different schema for each feed.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Protocol

import numpy as np


class Embeddings(Protocol):
    def lookup(self, indices: Any) -> np.ndarray: ...


HISTORY_FEATURE_NAMES = (
    "history_length",
    "history_valid_embedding_count",
    "history_item_count",
    "history_item_first_index",
    "history_item_recency",
    "history_item_weighted_share",
    "history_category_count",
    "history_category_share",
    "history_category_first_index",
    "history_category_recency",
    "history_category_weighted_share",
    "history_cosine_mean",
    "history_cosine_max",
    "history_cosine_weighted_mean",
    "history_cosine_recent_8_mean",
    "history_cosine_recent_8_max",
    "history_cosine_recent_32_mean",
    "history_cosine_recent_32_max",
    "history_cosine_recent_128_mean",
    "history_cosine_category_mean",
    "history_cosine_category_max",
    "history_latest_type_count",
    "history_latest_type_category_share",
    "history_latest_type_cosine_mean",
    "history_latest_type_cosine_max",
    "history_latest_source_count",
    "history_latest_source_category_share",
    "history_latest_source_cosine_mean",
    "history_latest_source_cosine_max",
)


def _array(feed: dict, key: str) -> np.ndarray:
    values = np.asarray(feed.get(key, []), dtype=np.int64)
    if values.ndim != 1:
        raise ValueError(f"{key} must be a one-dimensional sequence")
    return values


def _unit_vectors(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Embedding lookup must return a finite two-dimensional array")
    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 0
    unit = np.zeros_like(vectors)
    np.divide(vectors, norms[:, None], out=unit, where=valid[:, None])
    return unit, valid


def _matching_features(
    candidates: np.ndarray, history: np.ndarray, weights: np.ndarray, *, nonzero_codes: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Summarize positive object IDs or nonzero signed categorical codes."""
    size = len(candidates)
    counts = np.zeros(size, dtype=np.float32)
    first = np.full(size, -1, dtype=np.float32)
    recency = np.zeros(size, dtype=np.float32)
    share = np.zeros(size, dtype=np.float32)
    known = history != 0 if nonzero_codes else history > 0
    count_by_id = Counter(int(value) for value in history[known])
    first_by_id: dict[int, int] = {}
    weight_by_id: dict[int, float] = {}
    for index, (value, weight) in enumerate(zip(history, weights, strict=True)):
        if known[index]:
            first_by_id.setdefault(int(value), index)
            weight_by_id[int(value)] = weight_by_id.get(int(value), 0.0) + float(weight)
    denominator = float(weights.sum())
    for index, value in enumerate(candidates):
        if int(value) in count_by_id:
            counts[index] = count_by_id[int(value)]
            first[index] = first_by_id[int(value)]
            recency[index] = 1.0 / (first[index] + 1.0)
            share[index] = weight_by_id[int(value)] / denominator
    return counts, first, recency, share


def build_history_features(feed: dict, embeddings: Embeddings) -> dict[str, np.ndarray]:
    """Return 29 float32 arrays in candidate order, without reading target/pos.

    ``embeddings.lookup`` must zero-fill index -1 and reject invalid indices.
    Zero-length vectors are also treated as missing. Object IDs must be positive;
    categorical codes may be signed, with only 0 unknown. Ordinal weights have
    a half-life of 32 history events.
    Missing histories yield zeros except first-index features, which equal -1.
    """
    item_ids = _array(feed, "item_id")
    categories = _array(feed, "category_id")
    item_indices = _array(feed, "item_id__embedding_idx")
    n_candidates = len(item_ids)
    if len(categories) != n_candidates or len(item_indices) != n_candidates:
        raise ValueError("Candidate item, category, and embedding arrays must align")
    hist_items = _array(feed, "history__item_id")
    hist_categories = _array(feed, "history__category_id")
    hist_types = _array(feed, "history__event_type")
    hist_sources = _array(feed, "history__event_source")
    hist_indices = _array(feed, "history__item_id__embedding_idx")
    length = len(hist_items)
    if length > 256:
        raise ValueError("History must contain at most 256 events")
    if any(len(values) != length for values in (hist_categories, hist_types, hist_sources, hist_indices)):
        raise ValueError("History arrays must have the same length")

    result = {name: np.zeros(n_candidates, dtype=np.float32) for name in HISTORY_FEATURE_NAMES}
    result["history_length"].fill(length)
    weights = np.exp2(-np.arange(length, dtype=np.float32) / 32.0)
    for prefix, candidates, history, nonzero_codes in (
        ("history_item", item_ids, hist_items, False),
        ("history_category", categories, hist_categories, True),
    ):
        values = _matching_features(candidates, history, weights, nonzero_codes=nonzero_codes)
        for suffix, value in zip(("count", "first_index", "recency", "weighted_share"), values, strict=True):
            result[f"{prefix}_{suffix}"] = value
    if length == 0 or n_candidates == 0:
        return result
    result["history_category_share"] = result["history_category_count"] / np.float32(length)

    candidate_vectors, candidate_valid = _unit_vectors(embeddings.lookup(item_indices))
    history_vectors, history_valid = _unit_vectors(embeddings.lookup(hist_indices))
    if len(candidate_vectors) != n_candidates or len(history_vectors) != length:
        raise ValueError("Embedding lookup returned the wrong number of vectors")
    if candidate_vectors.shape[1] != history_vectors.shape[1]:
        raise ValueError("Candidate and history embedding dimensions differ")
    candidate_valid &= item_indices >= 0
    history_valid &= hist_indices >= 0
    candidate_vectors[~candidate_valid] = 0
    history_vectors[~history_valid] = 0
    result["history_valid_embedding_count"].fill(int(history_valid.sum()))
    similarities = np.clip(candidate_vectors @ history_vectors.T, -1.0, 1.0)

    def summarize(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        selected = mask & history_valid
        mean = np.zeros(n_candidates, dtype=np.float32)
        maximum = np.zeros(n_candidates, dtype=np.float32)
        if selected.any():
            vector = history_vectors[selected].mean(axis=0)
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                mean = np.clip(candidate_vectors @ (vector / norm), -1.0, 1.0)
            maximum = similarities[:, selected].max(axis=1)
        mean[~candidate_valid] = 0
        maximum[~candidate_valid] = 0
        return mean.astype(np.float32), maximum.astype(np.float32)

    all_events = np.ones(length, dtype=bool)
    result["history_cosine_mean"], result["history_cosine_max"] = summarize(all_events)
    if history_valid.any():
        selected_weights = weights * history_valid
        result["history_cosine_weighted_mean"] = (
            similarities @ selected_weights / selected_weights.sum()
        ).astype(np.float32)
    for recent in (8, 32, 128):
        mean, maximum = summarize(np.arange(length) < recent)
        result[f"history_cosine_recent_{recent}_mean"] = mean
        if recent != 128:
            result[f"history_cosine_recent_{recent}_max"] = maximum

    for category in np.unique(categories[categories != 0]):
        selected_candidates = categories == category
        mean, maximum = summarize(hist_categories == category)
        result["history_cosine_category_mean"][selected_candidates] = mean[selected_candidates]
        result["history_cosine_category_max"][selected_candidates] = maximum[selected_candidates]

    for field, codes in (("type", hist_types), ("source", hist_sources)):
        known = np.flatnonzero(codes != 0)
        if not len(known):
            continue
        mask = codes == codes[known[0]]
        prefix = f"history_latest_{field}"
        result[f"{prefix}_count"].fill(int(mask.sum()))
        counts = Counter(int(value) for value in hist_categories[mask] if value != 0)
        result[f"{prefix}_category_share"] = np.asarray(
            [counts.get(int(category), 0) / int(mask.sum()) if category != 0 else 0 for category in categories],
            dtype=np.float32,
        )
        result[f"{prefix}_cosine_mean"], result[f"{prefix}_cosine_max"] = summarize(mask)

    return result
