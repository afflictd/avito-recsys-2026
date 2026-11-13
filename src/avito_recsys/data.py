"""Shared streaming readers and candidate-aligned data access.

Parquet feeds remain nested until an explicit ``flatten_candidates`` call.
Embedding row numbers always address the table belonging to the same split.
"""

from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np


_SPLITS = {"train", "val", "test"}
_FLOAT_FIELDS = tuple(f"f{i}" for i in range(1, 6))
_CANDIDATE_FIELDS = ("item_id", "category_id", *_FLOAT_FIELDS, "item_id__embedding_idx")
_HISTORY_FIELDS = (
    "history__item_id", "history__category_id", "history__event_type",
    "history__event_source", "history__item_id__embedding_idx",
)


def _split_path(data_root: Path | str, split: str) -> Path:
    if split not in _SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected train, val, or test")
    return Path(data_root) / split


def _array_length(feed: Mapping, field: str) -> int:
    value = feed.get(field)
    if value is None or isinstance(value, (str, bytes)):
        raise ValueError(f"Feed {feed.get('feed_id')!r}: {field} must be an array")
    try:
        return len(value)
    except TypeError as error:
        raise ValueError(f"Feed {feed.get('feed_id')!r}: {field} must be an array") from error


def validate_feed(feed: Mapping) -> None:
    """Validate positional alignment without changing candidate or history order.

    All candidate columns and the user vector are required. History may be absent
    for synthetic fixtures; if any history column exists, all five must align.
    Target and position columns are optional, but checked whenever present.
    """
    if feed.get("feed_id") is None:
        raise ValueError("Every feed requires feed_id")
    length = _array_length(feed, "item_id")
    for field in _CANDIDATE_FIELDS:
        if _array_length(feed, field) != length:
            raise ValueError(f"Feed {feed['feed_id']!r}: candidate column {field} is misaligned")
    if len(set(feed["item_id"])) != length:
        raise ValueError(f"Feed {feed['feed_id']!r}: duplicate candidate item_id")
    if _array_length(feed, "user_embedding") != 128:
        raise ValueError(f"Feed {feed['feed_id']!r}: user_embedding must have 128 components")
    for field in ("target", "pos"):
        if field in feed and _array_length(feed, field) != length:
            raise ValueError(f"Feed {feed['feed_id']!r}: candidate column {field} is misaligned")
    if "target" in feed and any(value not in (0, 1) for value in feed["target"]):
        raise ValueError(f"Feed {feed['feed_id']!r}: target must be binary")
    if any(field in feed for field in _HISTORY_FIELDS):
        history_length = _array_length(feed, "history__item_id")
        if history_length > 256:
            raise ValueError(f"Feed {feed['feed_id']!r}: history exceeds 256 events")
        for field in _HISTORY_FIELDS:
            if _array_length(feed, field) != history_length:
                raise ValueError(f"Feed {feed['feed_id']!r}: history column {field} is misaligned")


def iter_feeds(
    data_root: Path | str, split: str, max_feeds: int | None = None,
) -> Iterator[dict]:
    """Yield validated dictionaries in sorted shard and original row order.

    Reading uses PyArrow batches of 64 feeds. ``None`` reads all rows; zero reads
    no rows. A positive integer limits complete feeds, never individual candidates.
    Sorting is by shard filename, not by timestamp; callers needing chronology
    must explicitly sort their observations before using labels as features.
    """
    split_path = _split_path(data_root, split)
    if max_feeds is not None:
        if isinstance(max_feeds, bool) or not isinstance(max_feeds, Integral):
            raise TypeError("max_feeds must be an integer or None")
        if max_feeds < 0:
            raise ValueError("max_feeds must be nonnegative or None")
        if max_feeds == 0:
            return
    files = sorted((split_path / "impressions").glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No impressions/part-*.parquet files in {split_path}")
    import pyarrow.parquet as pq

    emitted = 0
    for path in files:
        parquet = pq.ParquetFile(path)
        try:
            for batch in parquet.iter_batches(batch_size=64):
                for feed in batch.to_pylist():
                    validate_feed(feed)
                    yield feed
                    emitted += 1
                    if max_feeds is not None and emitted >= max_feeds:
                        return
        finally:
            parquet.close()


class EmbeddingStore:
    """Read-only access to the split's int8 C-order (N,128) item matrix."""

    dimension = 128

    def __init__(self, data_root: Path | str, split: str) -> None:
        directory = _split_path(data_root, split) / "item_embeddings"
        metadata = json.loads((directory / "data.meta").read_text(encoding="utf-8"))
        try:
            dtype = np.dtype(metadata["dtype"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Embedding metadata must specify dtype=int8") from error
        if dtype != np.dtype("int8"):
            raise ValueError("Embedding dtype must be int8")
        shape = metadata.get("shape")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(isinstance(value, bool) or not isinstance(value, Integral) for value in shape)
                or shape[0] < 0 or shape[1] != self.dimension):
            raise ValueError("Embedding shape must be (N,128) with nonnegative integer N")
        if metadata.get("order") != "C":
            raise ValueError("Embedding order must be C")
        self.shape = (int(shape[0]), self.dimension)
        self.dtype = dtype
        binary = directory / "data.memmap"
        expected = self.shape[0] * self.dimension * dtype.itemsize
        if binary.stat().st_size != expected:
            raise ValueError(f"Embedding file size mismatch: expected {expected} bytes")
        self._matrix = (
            np.memmap(binary, dtype=dtype, mode="r", shape=self.shape, order="C")
            if self.shape[0] else np.empty(self.shape, dtype=dtype)
        )
        self._closed = False

    def lookup(self, indices: Iterable[int] | np.ndarray) -> np.ndarray:
        """Return float32 vectors; ``-1`` maps to zero and never to the final row."""
        if self._closed:
            raise ValueError("EmbeddingStore is closed")
        array = np.asarray(indices if isinstance(indices, (list, tuple, np.ndarray)) else list(indices))
        if array.ndim != 1:
            raise ValueError("Embedding indices must be one-dimensional")
        if array.size == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        if array.dtype.kind not in "iu":
            raise TypeError("Embedding indices must be integers")
        if (array.dtype.kind == "i" and np.any(array < -1)) or np.any(array >= self.shape[0]):
            raise IndexError("Embedding index outside [-1,N)")
        present = array != -1
        result = np.zeros((len(array), self.dimension), dtype=np.float32)
        if np.any(present):
            result[present] = self._matrix[array[present].astype(np.int64)].astype(np.float32)
        return result

    def close(self) -> None:
        if not self._closed:
            if isinstance(self._matrix, np.memmap):
                self._matrix._mmap.close()
            self._closed = True

    def __enter__(self) -> "EmbeddingStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def flatten_candidates(feeds: Iterable[Mapping]):
    """Materialize one row per candidate, with shared scalars repeated.

    Histories, user vectors, positions and embedding indices are deliberately not
    repeated into this table. Feature builders access the original feed directly.
    Target is retained when every supplied feed contains it. Mixing labeled and
    unlabeled feeds raises rather than silently discarding supervision.
    """
    import polars as pl

    schema = {
        "feed_id": pl.Int32, "item_id": pl.Int32, "category_id": pl.Int8,
        **{field: pl.Float32 for field in _FLOAT_FIELDS},
    }
    columns: dict[str, list] = {field: [] for field in schema}
    optional_presence: dict[str, bool] = {}
    for feed in feeds:
        validate_feed(feed)
        length = len(feed["item_id"])
        for field, dtype in (("user_id", pl.Int32), ("timestamp", pl.Int32), ("target", pl.Int8)):
            present = field in feed
            if field in optional_presence and optional_presence[field] != present:
                raise ValueError(f"Cannot mix feeds with and without {field}")
            if field not in optional_presence:
                optional_presence[field] = present
                if present:
                    schema[field] = dtype
                    columns[field] = []
        columns["feed_id"].extend([feed["feed_id"]] * length)
        for field in ("item_id", "category_id", *_FLOAT_FIELDS):
            columns[field].extend(feed[field])
        for field in ("user_id", "timestamp"):
            if optional_presence[field]:
                columns[field].extend([feed[field]] * length)
        if optional_presence["target"]:
            columns["target"].extend(feed["target"])
    return pl.DataFrame(columns, schema=schema, strict=True)
