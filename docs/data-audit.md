# Data audit

The audit is a structural and descriptive pass. It does not train a model, download
data, infer anonymous feature meanings, or claim competition quality.

```python
import json
from avito_recsys.audit import audit_dataset

report = audit_dataset("/path/to/competition", max_feeds=1000)
print(json.dumps(report, indent=2, ensure_ascii=False))
# Omit max_feeds for a complete pass over every split.
```

`audit_feeds(feed_iterator, split="train")` audits an existing one-pass iterator,
including synthetic feeds, without importing Parquet libraries. `audit_dataset`
uses the lead's shared `iter_feeds` API and adds cross-split intersections.
Reports contain only JSON-compatible scalar values, dictionaries, and lists.

The report records candidate and history counts (min/max/mean), positive counts
and rates, empty histories, missing item embeddings (`-1`), unknown object IDs and
categories (`0`), timestamp range in Unix seconds and UTC, and exact distinct IDs.
Structural checks cover list alignment, binary labels, finite numerical features,
128-component user vectors, minimum five candidates, histories no longer than 256,
duplicate feed IDs and candidate IDs within a feed, and invalid negative IDs.
It reports missing labels in train/val and unexpected labels or positions in test.
Issue counts are per affected feed, except duplicate feed rows; at most ten example
issues are retained globally per split.

User IDs and candidate/history item IDs are counted separately. `item` includes
both candidate and historical IDs. Unknown object IDs are excluded from exact
distinct counts and intersections; feed ID zero is counted because it is not
documented as unknown. Cross-split overlaps include users, candidate items, items
including history, and feed IDs. Feed overlap should be zero in valid full data.

IDs are deduplicated in a temporary SQLite database with a 2 MiB page cache and
file-backed temporary storage. Python retains one feed and small fixed summaries,
not all identifiers. SQLite disk usage grows with distinct IDs; reserve temporary
disk space on the resource where data lives. Exact ID tracking can be slower than
approximate sketches. Closing the audit removes its temporary database.

With `max_feeds`, counts and intersections describe only the inspected prefixes,
not estimates for the whole dataset. Even without a limit, completeness depends
on the data root containing every original shard. A syntactically valid directory
is not proof that all official data files were supplied.

Not verified here: upper bounds against each embedding matrix, event-time order
or strict historical causality (published history arrays have no timestamps),
the semantics of anonymous features/events, and data provenance. The shared
embedding reader checks bounds when vectors are loaded. UTC date ranges should
be interpreted with the organizer's timezone when comparing calendar dates.

Current validation: standard-library unit tests use tiny artificial feeds and a
stub iterator. No real dataset audit has run; actual sizes, distributions, and
overlap statistics remain unknown until data is available on an authorized resource.
