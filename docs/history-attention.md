# Candidate-history attention

This direction scores each candidate against the user's event sequence. Candidate
queries combine f1..f5, normalized item vectors, missing-vector flags, categories,
and the normalized user vector. History keys/values contain item vectors, missing
flags, categories, event types/sources, and learned reverse-recency positions.
History index 0 is newest; no elapsed-time feature is invented. The score head
uses the candidate, user, and attended history context. Candidate order is not an
input. IDs are used only to associate predictions with rows.

Categorical codes are mapped losslessly from signed int8 into 0..255; unknown
code 0 has a zero embedding. There is no category-vocabulary fit on validation.
Missing item vectors stay zero after float32 conversion and normalization. Empty
histories receive zero context, with a masked sentinel to keep attention finite.

## API

```python
import json
from avito_recsys.models.history_attention import (
    train_history_attention, predict_history_attention,
)

config = json.load(open("configs/history_attention.json"))
train_history_attention("/path/to/competition", "runs/history-01", config)
predict_history_attention(
    "/path/to/competition", "runs/history-01/model.pt",
    split="test", output_path="runs/history-01/submission.parquet", device="cuda",
)
```

`HistoryAttentionConfig` accepts the JSON config keys. For CPU smoke tests use
`device="cpu"`, `epochs=1`, and small positive `train_feeds`/`val_feeds` limits.
The shipped GPU configuration starts with batches of 4 whole feeds, width 64,
4 heads and a maximum history length of 256. AMP is CUDA-only; when two CUDA
devices are visible, `multi_gpu=true` uses DataParallel. This uses both T4s but
does not combine their memory into one pool. Reduce batch size/history length
if observed memory use requires it; no hardware benchmark has been run.

Parquet is streamed once per epoch and embeddings are read from a split-specific
memmap. A bounded raw-feed shuffle buffer avoids loading the full dataset.
DataLoader workers stay at 0 to prevent duplicate iterable streams. Padding
candidate/history axes are independent; candidate padding is excluded from loss
and predictions. BCE is averaged within each feed, then across feeds.

The official temporal val chooses the best checkpoint using `selection_metric`
(default full `ndcg`). Every epoch reports full NDCG, NDCG@10, and NDCG@30 so the
ambiguous public cutoff wording is not conflated. Output directories must be new.
Artifacts: `config.json`, `model.pt`, `val_predictions.parquet`, `metrics.json`,
`history.json`, `run.json` with revision, counts, device and elapsed time.
There is no optimizer-resume implementation. Load only trusted model checkpoints.

## Validation status

Synthetic tests cover empty-history finite gradients, candidate permutation
equivariance, history padding isolation, absence of target/position leakage,
history-order sensitivity, and malformed arrays. They skip when optional torch
is unavailable. This module has not been trained on competition data, and no
competition quality or T4 throughput is claimed.
