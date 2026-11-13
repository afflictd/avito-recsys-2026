# Temporal ID statistics

This direction supplies an independent, lightweight feature generator; it does not
claim a measured competition improvement. No real competition data has been used.
It needs only NumPy and runs on CPU. It is suitable for adding to the tabular ranker.

## API

```python
from avito_recsys.features.collaborative import TemporalStatistics

state = TemporalStatistics(prior_strength=20.0, max_keys_per_table=500_000)
for feed, features in state.iter_training_features(chronological_train_feeds):
    # Persist candidate-aligned training features immediately, keyed by feed_id/item_id.
    pass
state.save("runs/id-stats/state.json")

frozen = TemporalStatistics.load("runs/id-stats/state.json")
val_features = frozen.transform_feed(one_val_feed)
```

`fit(feeds)` consumes the same training iterator while discarding its feature arrays.
`metadata()` records schema, cutoff timestamp, smoothing configuration, counts, table
sizes, and dropped updates. `transform_feed` returns 23 float32 arrays in candidate
order and never reads `target`, `pos`, or the order of candidates as a feature.

For each user, item, category, user-item pair and user-category pair, the feature
schema contains a smoothed response rate, `log1p` impression count, `log1p` positive
count, and seen flag. It also includes the smoothed global rate and each candidate's
historical share of that user's item/category impressions. Impressions count each
candidate occurrence, not unique users or unique feeds. ID zero is never accumulated
into an entity table; unknown entities receive the global prior and zero counts.

The global prior is `(positives + strength * base_rate) / (impressions + strength)`;
entity rate is `(entity_positives + strength * global_prior) /
(entity_impressions + strength)`. All counts are historical supervised signals,
not estimates corrected for exposure or position bias.

## Temporal safety and integration

Training feeds must be **globally sorted by timestamp**, including across Parquet
parts. Sorting filenames is insufficient. The shared `iter_feeds` does not promise
chronological order; perform an external/disk-backed sort or chronological export
before passing its output here. The generator refuses decreasing or reopened
timestamps. It buffers equal timestamps, builds every group's features using only
earlier groups, then commits the group's labels. Same-timestamp feeds never use
one another's labels. Fully consume the iterator to fit all input feeds. State is
committed group by group, so a later invalid group does not undo preceding groups.

Do not fit on all train labels and then transform the same train: that leaks labels.
Use the yielded forward-only features for training. Inference requires timestamp
strictly after the saved training cutoff and stays frozen across val and test.
Do not update the state using val targets while tuning or producing test scores.
The default prior is a fixed 0.5, not a rate estimated from future train labels.
Changing targets in the current/future timestamp groups cannot change earlier features.

## Memory

Counts use Python dictionaries, so uncapped mode grows with distinct entity/pair
keys and can exceed desktop RAM. `max_keys_per_table` explicitly limits each of the
five dictionaries; existing keys continue updating, but unseen keys beyond the cap
remain unseen. Dropped new-key updates are reported separately per table. This
approximation favors keys first encountered in time and must be evaluated on val.
The global counts remain exact. Persisted JSON can be large; cap tables or implement
a disk-backed store before fitting uncapped full-scale interactions.

Only one timestamp group is buffered. `max_tied_feeds` defaults to 100,000 and raises
before updating an oversized group; decrease it on a small machine. Memory also
depends on candidate list sizes and the 23 arrays per buffered feed. No automatic
sampling, eviction, hash collisions or silent timestamp splitting is used.

Synthetic tests check future-label independence, tied-timestamp isolation, frozen
inference, unknown IDs, capacity reporting, state round trips and ordering errors.
Real-data quality, fitting time and memory usage remain unmeasured.
