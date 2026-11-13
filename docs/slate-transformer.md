# Candidate-set Transformer

`avito_recsys.models.slate_transformer` exposes `SlateTransformer`, `SlateDataset`,
`collate_feeds`, `train(data_root, output_dir, config=None)`, and
`predict(data_root, model_dir, split="test", max_feeds=None, device="cpu", batch_size=16)`.
`train` returns run metadata; `predict` returns a Polars frame with int32 feed/item
keys and float32 raw-logit scores. The package itself does not require torch.
Calling this direction requires PyTorch >=2.3 plus the core dependencies.

The model projects normalized user and item vectors to width 64. Candidate inputs
also include five numeric features, a train-only category embedding, and a missing
item-vector indicator. Two Transformer layers with four heads contextualize all
candidates with the user. No candidate position, item ID, target, or original rank
is an input feature. Candidate permutations therefore permute scores in evaluation
mode up to floating point rounding. Padding cannot contribute attention keys,
training loss, validation scores, or prediction rows. User embeddings and item
embeddings are cast to float32 before normalization; zero vectors stay zero.

Each minibatch contains whole feeds. BCE optimizes real candidate logits; validation
uses equal-feed NDCG and the best checkpoint is selected by `selection_metric`
(`ndcg` by default). Full NDCG, @10 and @30 are all saved separately. Category zero
and unseen validation/test categories use an all-zero category embedding.

Training writes config.json, model.pt, metrics.json, val_predictions.parquet and
run.json. It rejects an existing output directory. model.pt carries the model
dimensions and exact training category mapping, so inference never relearns a
test vocabulary. Test embeddings are read from the test table.

## Resource settings

Without a config, training defaults to CPU. `configs/slate_transformer.json` is a
starting configuration for one Kaggle T4, with CUDA AMP and batch size 16. These
settings have not been benchmarked on competition data. Reduce batch size for long
feeds or limited GPU memory. Attention memory grows with the square of the longest
feed in a batch. Candidate metadata and user vectors live in host RAM; item vectors
remain memory-mapped. Set train_feeds/val_feeds to a positive limit for an explicit
subset experiment; null reads all feeds.

T4 x2 does not automatically combine memory. Setting data_parallel=true uses
PyTorch DataParallel across visible GPUs for training; this is an optional baseline
mechanism, not an optimized distributed implementation. Batch size is global and
must be large enough to keep both GPUs useful. Inference defaults to a single CPU
or one explicitly requested CUDA device. The default num_workers=0 avoids copying
large dataset metadata or issues with multiprocessing memmaps.
For an explicit device such as cuda:1, that visible device becomes the DataParallel
primary and output device; other visible GPUs follow it in the device list. Signed
nonzero int8 category codes are valid known categories; only zero is reserved as
the unknown category code.

Tests cover candidate permutation equivariance, padding isolation, padded-target
exclusion, and category vocabulary transfer. Optional model tests skip when torch
is unavailable. No real training or competition-quality measurement has been run.
