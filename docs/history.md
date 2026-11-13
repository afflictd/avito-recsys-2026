# History feature direction

`avito_recsys.features.history.build_history_features(feed, embeddings)` returns a
fixed schema of 29 candidate-aligned `float32` arrays. `HISTORY_FEATURE_NAMES` gives
their stable order. The builder uses NumPy only; `embeddings.lookup(indices)` must
return float32 vectors and zero-fill missing index `-1`.

Families:

* History length and number of nonzero available vectors.
* Repeated item and category counts, first matching event index (`-1` if absent),
  reciprocal recency `1/(index+1)`, and recency-weighted share. Category share uses
  all history events as denominator, including unknown categories.
* Cosine to a mean of unit history vectors, maximum event cosine, and weighted
  mean event cosine. The ordinal weighting half-life is 32 events.
* Cosine to recent 8/32/128-event mean vectors, maxima for recent 8/32 events,
  and mean/max cosine for the candidate's own category.
* The most recent known nonzero event type and source define two additional
  subsets. Features are subset count, category share, and mean/max cosine.
  Anonymous codes never become numerical ordinal features or dynamic keys.

History is newest first. There are no per-event timestamps, so these features
measure event-order recency, not elapsed time. Zero IDs/categories do not match;
zero event codes do not define conditioned subsets. Missing or zero-length
embeddings are excluded from cosine aggregates. A negative maximum remains
negative when all available matches are negative; missing vectors do not add a
spurious zero competitor. Empty history yields zeros, except first-index=-1.

`target`, `pos`, timestamp, and candidate order are never read. The builder has no
fitted state, cross-feed statistics, or access to future labels. History supplied
in the dataset is treated as the organizer's as-of snapshot.

Validation so far is synthetic numerical testing only. Actual quality and the
best history windows/half-life require official temporal val experiments and
ablations against the same tabular model without these features.

Run the checks with `PYTHONPATH=src python -m unittest discover -s tests -p test_history.py`.
