# Shared contracts

Package: `avito_recsys`, Python >=3.11, src layout. Core dependencies: numpy, polars,
pyarrow. CatBoost and torch are optional. Never import torch/catboost at package import.

## Data

`data_root/{train,val,test}/impressions/part-*.parquet` has one feed per row. All
candidate lists have aligned indices; histories have their own aligned length (0..256,
newest first). `target` only train/val, `pos` only train. Do not use either as an inference
feature. Shared IDs cross splits; embedding row indices do not.

The lead implements `avito_recsys.data`:

* `iter_feeds(data_root: Path | str, split: str, max_feeds: int | None = None)` yields
  dictionaries (one feed, arrays represented by Python lists).
* `EmbeddingStore(data_root, split)` opens split/item_embeddings/data.meta and .memmap.
  `.lookup(indices)` returns float32 array [len(indices),128]; -1 yields zeros, indices
  below -1 or out of range raise. `.dimension` is 128.
* `flatten_candidates(feeds)` returns a Polars DataFrame: feed_id, item_id, category_id,
  f1..f5 plus target when supplied. Maintains feed and candidate order. Extra shared
  feed columns user_id/timestamp may be repeated. Never explodes history alongside candidates.

Feature builders should accept a single `feed: dict` and `embeddings` object with
`.lookup(indices)`. Return `dict[str, np.ndarray]` with one value per candidate.
Neural dataset implementations may use iter_feeds and EmbeddingStore.

## Evaluation/artifacts

Predictions: Polars frame or Parquet, unique `(feed_id,item_id)` keys, finite `score`.
Submission casts keys int32 and score float32 and exactly matches sample_submission keys.
Validation predictions must include every candidate of each selected val feed.
`avito_recsys.metrics.evaluate_predictions(predictions, labels)` accepts Polars frames;
labels has feed_id,item_id,target. Returns dict with `ndcg`, `ndcg_at_10`, `ndcg_at_30`,
`feeds`, `rows`. All feeds equal weight, ties pessimistic (negatives first), no positives=1.
Full NDCG is reported separately from @30; official wording is ambiguous, don't conflate.
`avito_recsys.metrics.ndcg(targets, scores, cutoff=None)` evaluates one feed.

Runs go in ignored `runs/<name>/`, containing config.json, metrics.json, val_predictions.parquet,
model-specific weights, and run.json with code revision, split sizes, elapsed time.
No real training or quality claims until actual data is available on an authorized resource.

## Ownership

* lead: shared modules, pyproject.toml, README, CLI, scripts, Kaggle notebook, integration
* audit agent: src/avito_recsys/audit.py, tests/test_audit.py, docs/data-audit.md
* tabular agent: src/avito_recsys/models/tabular.py, tests/test_tabular.py, configs/tabular.json, docs/tabular.md
* history agent: src/avito_recsys/features/history.py, tests/test_history.py, docs/history.md
* history-neural agent: src/avito_recsys/models/history_attention.py, tests/test_history_attention.py, configs/history_attention.json, docs/history-attention.md
* slate-neural agent: src/avito_recsys/models/slate_transformer.py, tests/test_slate_transformer.py, configs/slate_transformer.json, docs/slate-transformer.md
* collaborative agent: src/avito_recsys/features/collaborative.py, tests/test_collaborative.py, docs/collaborative.md

Keep code reviewable. Each agent provides callable functions/classes and documented API.
Use standard library unittest so tests work without pytest; optional-dependency tests skip
when that dependency is absent. Lead can integrate CLI commands after APIs stabilize.
