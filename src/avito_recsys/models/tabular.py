"""Candidate-aligned CatBoost ranking with optional history features.

Heavy dependencies are imported inside training/prediction functions. Neither labels,
IDs, timestamp, source positions, nor candidate array order are model features.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_CONFIG: dict[str, Any] = {
    "iterations": 1000,
    "depth": 6,
    "learning_rate": 0.08,
    "l2_leaf_reg": 5.0,
    "loss_function": "YetiRank",
    "eval_metric": "NDCG:top=30;type=Base",
    "task_type": "CPU",
    "thread_count": 4,
    "random_seed": 666,
    "early_stopping_rounds": 50,
    "verbose": 100,
    "max_train_feeds": None,
    "max_val_feeds": None,
    "use_history": False,
}


def _relative_features(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-score and average-tie percentile, invariant to candidate permutation."""
    mean = float(np.mean(values, dtype=np.float64))
    std = float(np.std(values, dtype=np.float64))
    zscore = (values - mean) / std if std > 1e-12 else np.zeros_like(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    # Average zero-based ranks divided by n-1. Constant lists receive 0.5.
    ranks = np.cumsum(counts) - (counts + 1) / 2
    percentile = ranks[inverse] / (len(values) - 1) if len(values) > 1 else np.zeros(1)
    return zscore.astype(np.float32), percentile.astype(np.float32)


def build_features(feed: dict, embeddings: Any, use_history: bool = False) -> dict[str, np.ndarray]:
    """Build one feature value per candidate; preserve the input candidate order.

    `embeddings.lookup(indices)` must return float32 item vectors with missing (-1)
    entries zero-filled, as specified by :class:`avito_recsys.data.EmbeddingStore`.
    Empty feeds and nonfinite inputs are rejected instead of silently changing rows.
    """
    n = len(feed["item_id"])
    if n == 0:
        raise ValueError("Cannot rank an empty feed")
    features: dict[str, np.ndarray] = {}
    category = np.asarray(feed["category_id"])
    if category.shape != (n,):
        raise ValueError("category_id must have one entry per candidate")
    features["category_id"] = category.astype(str)
    for name in ("f1", "f2", "f3", "f4", "f5"):
        values = np.asarray(feed[name], dtype=np.float32)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain {n} finite candidate values")
        features[name] = values
        features[f"{name}__zscore"], features[f"{name}__percentile"] = _relative_features(values)

    indices = np.asarray(feed["item_id__embedding_idx"], dtype=np.int64)
    if indices.shape != (n,) or (indices < -1).any():
        raise ValueError("Invalid candidate embedding indices")
    items = np.asarray(embeddings.lookup(indices), dtype=np.float32)
    user = np.asarray(feed["user_embedding"], dtype=np.float32)
    if items.ndim != 2 or items.shape[0] != n or user.shape != (items.shape[1],):
        raise ValueError("User and candidate embeddings have inconsistent dimensions")
    if not np.isfinite(items).all() or not np.isfinite(user).all():
        raise ValueError("Embeddings must be finite")
    # Do not rely on the store's missing-vector convention to compute dot/norm.
    items = items.copy()
    items[indices == -1] = 0
    dots = items @ user
    item_norm = np.linalg.norm(items, axis=1)
    denominator = item_norm * np.linalg.norm(user)
    cosine = np.divide(dots, denominator, out=np.zeros(n, dtype=np.float32), where=denominator > 0)
    features.update(
        embedding_dot=dots,
        embedding_cosine=cosine,
        embedding_missing=(indices == -1).astype(np.float32),
        embedding_item_norm=item_norm,
        feed_size=np.full(n, n, dtype=np.float32),
    )
    _, inverse, counts = np.unique(category, return_inverse=True, return_counts=True)
    features["category_share"] = (counts[inverse] / n).astype(np.float32)
    for name in ("embedding_dot", "embedding_cosine"):
        features[f"{name}__zscore"], features[f"{name}__percentile"] = _relative_features(features[name])

    if use_history:
        from avito_recsys.features.history import build_history_features

        for name, values in build_history_features(feed, embeddings).items():
            key = name
            values = np.asarray(values, dtype=np.float32)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError(f"History feature {name} is not finite and candidate-aligned")
            features[key] = values
    return features


def build_table(data_root: str | Path, split: str, *, max_feeds: int | None = None,
                use_history: bool = False, require_target: bool = False):
    """Materialize a split's candidate features in RAM for a CatBoost Pool.

    Embedding tables remain memory mapped. Use max_feeds for memory-bounded pilots;
    full ranking training still requires RAM for all selected candidate features.
    """
    import polars as pl
    from avito_recsys.data import EmbeddingStore, iter_feeds

    store = EmbeddingStore(data_root, split)
    columns: dict[str, list] | None = None
    schema: list[str] | None = None
    for feed in iter_feeds(data_root, split, max_feeds=max_feeds):
        features = build_features(feed, store, use_history)
        if schema is None:
            schema = list(features)
            columns = {name: [] for name in ["feed_id", "item_id", *schema]}
            if require_target:
                columns["target"] = []
        elif list(features) != schema:
            raise ValueError("Feature schema changed between feeds")
        n = len(feed["item_id"])
        columns["feed_id"].extend([feed["feed_id"]] * n)
        columns["item_id"].extend(feed["item_id"])
        for name, values in features.items():
            columns[name].extend(values.tolist())
        if require_target:
            target = np.asarray(feed.get("target", []))
            if target.shape != (n,) or not np.isin(target, [0, 1]).all():
                raise ValueError(f"Missing or invalid targets for feed {feed['feed_id']}")
            columns["target"].extend(target.astype(int).tolist())
    if columns is None:
        raise ValueError(f"No feeds found in {split}")
    table = pl.DataFrame(columns)
    if table.select(pl.struct(["feed_id", "item_id"]).is_duplicated().any()).item():
        raise ValueError(f"Duplicate (feed_id,item_id) keys in {split}")
    table = table.with_columns(
        pl.col("feed_id", "item_id").cast(pl.Int32),
        pl.col("category_id").cast(pl.String),
        *[pl.col(name).cast(pl.Float32) for name in schema if name != "category_id"],
    )
    # A feed must remain contiguous in a CatBoost Pool even if source files interleave.
    return table.sort("feed_id", maintain_order=True), schema


def _pool(table, schema: list[str], *, labeled: bool):
    from catboost import Pool

    return Pool(
        table.select(schema).to_numpy(),
        label=table["target"].to_numpy() if labeled else None,
        group_id=table["feed_id"].to_numpy(),
        cat_features=[schema.index("category_id")],
        feature_names=schema,
    )


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def train(data_root: str | Path, output_dir: str | Path, config: dict | None = None) -> dict:
    """Train on official train, select by val NDCG@30, save auditable run artifacts.

    Config merges DEFAULT_CONFIG; CatBoost options can be overridden via their native
    names. Existing nonempty output directories are rejected to avoid overwriting runs.
    """
    from catboost import CatBoostRanker
    from avito_recsys.metrics import evaluate_predictions
    import polars as pl

    options = {**DEFAULT_CONFIG, **(config or {})}
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    _json_write(output / "config.json", options)
    started = time.perf_counter()
    train_table, schema = build_table(data_root, "train", max_feeds=options["max_train_feeds"],
                                     use_history=options["use_history"], require_target=True)
    val_table, val_schema = build_table(data_root, "val", max_feeds=options["max_val_feeds"],
                                      use_history=options["use_history"], require_target=True)
    if schema != val_schema:
        raise ValueError("Train and validation schemas differ")
    params = {k: v for k, v in options.items()
              if k not in {"max_train_feeds", "max_val_feeds", "use_history", "early_stopping_rounds"}}
    params["allow_writing_files"] = False
    model = CatBoostRanker(**params)
    model.fit(_pool(train_table, schema, labeled=True),
              eval_set=_pool(val_table, schema, labeled=True), use_best_model=True,
              early_stopping_rounds=options["early_stopping_rounds"])
    predictions = val_table.select("feed_id", "item_id").with_columns(
        pl.Series("score", model.predict(_pool(val_table, schema, labeled=False)), dtype=pl.Float32)
    )
    metrics = evaluate_predictions(predictions, val_table.select("feed_id", "item_id", "target"))
    model.save_model(str(output / "model.cbm"))
    _json_write(output / "feature_schema.json", {"features": schema, "categorical": ["category_id"],
                                                "use_history": options["use_history"]})
    predictions.write_parquet(output / "val_predictions.parquet")
    _json_write(output / "metrics.json", metrics)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
                              capture_output=True, text=True, check=False).stdout.strip() or None
    metadata = {"model": "catboost_ranker", "code_revision": revision,
                "elapsed_seconds": time.perf_counter() - started,
                "train_feeds": train_table["feed_id"].n_unique(), "train_rows": len(train_table),
                "val_feeds": val_table["feed_id"].n_unique(), "val_rows": len(val_table),
                "tree_count": model.tree_count_, "metrics": metrics}
    _json_write(output / "run.json", metadata)
    return metadata


def predict(data_root: str | Path, model_dir: str | Path, split: str = "test",
            max_feeds: int | None = None):
    """Return all selected split candidates with float32 scores and int32 keys."""
    import polars as pl
    from catboost import CatBoostRanker

    model_dir = Path(model_dir)
    saved = json.loads((model_dir / "feature_schema.json").read_text())
    table, schema = build_table(data_root, split, max_feeds=max_feeds, use_history=saved["use_history"])
    if schema != saved["features"]:
        raise ValueError("Prediction features do not match the trained schema")
    model = CatBoostRanker()
    model.load_model(str(model_dir / "model.cbm"))
    scores = model.predict(_pool(table, schema, labeled=False))
    if not np.isfinite(scores).all():
        raise ValueError("Model produced nonfinite scores")
    return table.select("feed_id", "item_id").with_columns(pl.Series("score", scores, dtype=pl.Float32))
