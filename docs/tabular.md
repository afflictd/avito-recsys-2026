# Tabular ranking direction

This implementation is a baseline to measure, not a claimed competition improvement.
No real competition training or validation has been run for it yet.

## API

```python
import json
from avito_recsys.models.tabular import train, predict
config = json.load(open("configs/tabular.json"))
config.update(max_train_feeds=2000, max_val_feeds=500)
run = train("/path/to/competition", "runs/tabular-pilot", config)
predictions = predict("/path/to/competition", "runs/tabular-pilot", split="test")
predictions.write_parquet("runs/tabular-pilot/test_predictions.parquet")
```

`build_features(feed, embeddings, use_history=False)` returns candidate-aligned NumPy
arrays and works without CatBoost or Polars. `build_table(...)` materializes selected
feeds for a CatBoost Pool. `train` and `predict` import CatBoost lazily.

Run output contains config.json, feature_schema.json, model.cbm,
val_predictions.parquet, metrics.json, and run.json. Training rejects nonempty output
directories. Prediction validates the saved schema. Keys are int32 and scores are
float32. Before submission, use the lead pipeline's sample key-coverage check.

## Features and selection

Features: f1–f5, category, float32 user/item dot product and cosine, item norm,
missing-vector flag, feed size, category share, within-feed z-scores and average-tie
percentiles for numerical features and embedding similarity. They are invariant to
candidate permutation. Constant groups have zero z-score and percentile 0.5 (a
singleton has percentile 0). No target, source position, timestamp, user ID, item ID,
or array index is a model input. Set `use_history=true` to add the history builder.

Selection uses official val NDCG@30 with early stopping. Reports keep full NDCG,
NDCG@10 and NDCG@30 separately because competition wording does not resolve the
primary cutoff unambiguously. Do not select configurations on test. Combining ID
statistics requires a separate time-safe training construction.

## Resources and checks

CPU is default; `thread_count` limits use. For Kaggle change `task_type` to `GPU`;
native CatBoost `devices="0:1"` can select both visible T4s. GPU parameter errors
fail visibly. Embeddings stay in int8 memmaps and convert per feed. Both training
and prediction materialize selected feature tables in RAM: first measure a small
whole-feed pilot on the laptop, then run full training where memory permits.

`PYTHONPATH=src python -m unittest discover -s tests -p test_tabular.py` checks
overflow prevention, missing/zero vectors, ties, permutation, label/position/ID
exclusion and invalid inputs. A tiny CPU CatBoost save/load test skips if optional
CatBoost/Polars dependencies are absent. Synthetic tests are not competition scores.
