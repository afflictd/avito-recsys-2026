"""Candidate-conditioned attention over the user's ordered event history.

Torch is optional for the rest of the package. No competition data is loaded at import.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, IterableDataset, get_worker_info
except ImportError as exc:
    raise ImportError("History attention requires the optional torch dependency.") from exc


@dataclass
class HistoryAttentionConfig:
    epochs: int = 5
    batch_size: int = 4
    width: int = 64
    heads: int = 4
    dropout: float = 0.1
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    max_history: int = 256
    train_feeds: int | None = None
    val_feeds: int | None = None
    shuffle_buffer: int = 128
    seed: int = 42
    device: str = "cpu"
    amp: bool = True
    multi_gpu: bool = True
    selection_metric: str = "ndcg"
    grad_clip: float = 1.0

    def __post_init__(self):
        if self.width < 1 or self.heads < 1 or self.width % self.heads:
            raise ValueError("width must be positive and divisible by heads")
        if not 1 <= self.max_history <= 256:
            raise ValueError("max_history must be in 1..256")
        if self.epochs < 1 or self.batch_size < 1 or self.shuffle_buffer < 1:
            raise ValueError("epochs, batch_size and shuffle_buffer must be positive")
        if self.selection_metric not in {"ndcg", "ndcg_at_10", "ndcg_at_30"}:
            raise ValueError("Unsupported checkpoint selection metric")
        for limit in (self.train_feeds, self.val_feeds):
            if limit is not None and limit < 1:
                raise ValueError("Feed limits must be positive or null")


def _codes(values):
    """Losslessly map signed int8 codes to 0..255, with 0 still unknown."""
    return torch.as_tensor(np.asarray(values, dtype=np.int64) % 256)


def tensorize_feed(feed: dict, embeddings, max_history: int = 256) -> dict:
    """Convert a feed without using target, position, or candidate order as features."""
    m = len(feed["item_id"])
    if not m:
        raise ValueError("A feed must contain candidates")
    candidate_fields = ["category_id", "item_id__embedding_idx", *[f"f{i}" for i in range(1, 6)]]
    if any(len(feed[name]) != m for name in candidate_fields):
        raise ValueError("Candidate arrays must have equal lengths")
    if "target" in feed and len(feed["target"]) != m:
        raise ValueError("Target and candidate lengths differ")
    history_fields = ["history__item_id", "history__category_id", "history__event_type",
                      "history__event_source", "history__item_id__embedding_idx"]
    h = len(feed[history_fields[0]])
    if any(len(feed[name]) != h for name in history_fields):
        raise ValueError("History arrays must have equal lengths")
    h = min(h, max_history)
    user = torch.tensor(feed["user_embedding"], dtype=torch.float32)
    if user.shape != (128,):
        raise ValueError("Expected a 128-dimensional user embedding")
    indices = np.asarray(feed["item_id__embedding_idx"], dtype=np.int64)
    hist_indices = np.asarray(feed["history__item_id__embedding_idx"][:h], dtype=np.int64)
    return {
        "feed_id": int(feed["feed_id"]),
        "item_id": torch.tensor(feed["item_id"], dtype=torch.int64),
        "user": F.normalize(user, dim=0),
        "items": F.normalize(torch.from_numpy(embeddings.lookup(indices)), dim=-1),
        "floats": torch.tensor([[feed[f"f{i}"][j] for i in range(1, 6)] for j in range(m)], dtype=torch.float32),
        "item_missing": torch.tensor(indices == -1, dtype=torch.float32),
        "category": _codes(feed["category_id"]),
        "history_items": F.normalize(torch.from_numpy(embeddings.lookup(hist_indices)), dim=-1),
        "history_missing": torch.tensor(hist_indices == -1, dtype=torch.float32),
        "history_category": _codes(feed["history__category_id"][:h]),
        "history_type": _codes(feed["history__event_type"][:h]),
        "history_source": _codes(feed["history__event_source"][:h]),
        "target": torch.tensor(feed.get("target", [0] * m), dtype=torch.float32),
        "labeled": "target" in feed,
    }


class HistoryDataset(IterableDataset):
    """Stream Parquet each epoch; keep only a bounded shuffle buffer in RAM.

    Workers deliberately stay disabled: parallel iterators would duplicate the stream.
    Memmaps are opened in __iter__, avoiding large eager dataset copies.
    """

    def __init__(self, data_root, split, max_feeds=None, max_history=256,
                 shuffle_buffer=1, seed=42):
        self.data_root, self.split = str(data_root), split
        self.max_feeds, self.max_history = max_feeds, max_history
        self.shuffle_buffer, self.seed, self.epoch = shuffle_buffer, seed, 0

    def __iter__(self):
        if get_worker_info() is not None:
            raise RuntimeError("Use num_workers=0 to avoid duplicate feed streams")
        from avito_recsys.data import EmbeddingStore, iter_feeds

        store = EmbeddingStore(self.data_root, self.split)
        rng = random.Random(self.seed + self.epoch)
        buffer = []
        for feed in iter_feeds(self.data_root, self.split, self.max_feeds):
            if self.shuffle_buffer == 1:
                yield tensorize_feed(feed, store, self.max_history)
                continue
            buffer.append(feed)
            if len(buffer) >= self.shuffle_buffer:
                yield tensorize_feed(buffer.pop(rng.randrange(len(buffer))), store, self.max_history)
        rng.shuffle(buffer)
        for feed in buffer:
            yield tensorize_feed(feed, store, self.max_history)


def collate_history(feeds: list[dict]) -> dict:
    """Pad candidate/history axes independently; retain at least one history slot."""
    if not feeds:
        raise ValueError("Cannot collate an empty batch")
    counts = torch.tensor([len(f["item_id"]) for f in feeds])
    histories = torch.tensor([len(f["history_items"]) for f in feeds])
    m, h = int(counts.max()), max(1, int(histories.max()))
    batch = {
        "user": torch.stack([f["user"] for f in feeds]),
        "feed_id": torch.tensor([f["feed_id"] for f in feeds]),
        "valid": torch.arange(m)[None, :] < counts[:, None],
        "history_valid": torch.arange(h)[None, :] < histories[:, None],
        "labeled": torch.tensor([f["labeled"] for f in feeds]),
    }
    candidate_keys = ("item_id", "items", "floats", "item_missing", "category", "target")
    history_keys = ("history_items", "history_missing", "history_category", "history_type", "history_source")
    for keys, length in ((candidate_keys, m), (history_keys, h)):
        for key in keys:
            shape = (len(feeds), length, *feeds[0][key].shape[1:])
            values = torch.zeros(shape, dtype=feeds[0][key].dtype)
            for i, feed in enumerate(feeds):
                values[i, :len(feed[key])] = feed[key]
            batch[key] = values
    return batch


class HistoryAttentionRanker(nn.Module):
    def __init__(self, config: HistoryAttentionConfig):
        super().__init__()
        width = config.width
        self.category = nn.Embedding(256, 8, padding_idx=0)
        self.event_type = nn.Embedding(256, 8, padding_idx=0)
        self.event_source = nn.Embedding(256, 8, padding_idx=0)
        self.recency = nn.Embedding(config.max_history, 8)
        self.user = nn.Linear(128, width)
        self.candidate = nn.Linear(128 + 5 + 1 + 8, width)
        self.history = nn.Linear(128 + 1 + 8 * 4, width)
        self.attention = nn.MultiheadAttention(width, config.heads, dropout=config.dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.scorer = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(),
                                    nn.Dropout(config.dropout), nn.Linear(width, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        user = self.user(batch["user"])[:, None, :]
        candidates = self.candidate(torch.cat((batch["items"], batch["floats"],
                                               batch["item_missing"][..., None],
                                               self.category(batch["category"])), dim=-1))
        positions = torch.arange(batch["history_items"].shape[1], device=user.device)
        history = self.history(torch.cat((batch["history_items"], batch["history_missing"][..., None],
                                         self.category(batch["history_category"]),
                                         self.event_type(batch["history_type"]),
                                         self.event_source(batch["history_source"]),
                                         self.recency(positions)[None].expand(user.shape[0], -1, -1)), dim=-1))
        has_history = batch["history_valid"].any(dim=1)
        # An all-masked key sequence creates NaNs in softmax. Use one zero sentinel
        # for empty histories, then explicitly discard its resulting context.
        history = history.masked_fill(~batch["history_valid"][..., None], 0)
        allowed = batch["history_valid"].clone()
        allowed[~has_history, 0] = True
        context, _ = self.attention(candidates + user, history, history,
                                    key_padding_mask=~allowed, need_weights=False)
        context = context.masked_fill(~has_history[:, None, None], 0)
        return self.scorer(torch.cat((self.norm(candidates + user), context,
                                      user.expand_as(candidates)), dim=-1)).squeeze(-1)


def _device(name: str):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    return device


def _loader(data_root, split, config, training=False, max_feeds=None):
    dataset = HistoryDataset(data_root, split, max_feeds, config.max_history,
                             config.shuffle_buffer if training else 1, config.seed)
    return DataLoader(dataset, batch_size=config.batch_size, collate_fn=collate_history, num_workers=0)


def _predict(model, loader, device, require_labels=False):
    import polars as pl

    model.eval()
    parts, labels = [], []
    with torch.inference_mode():
        for cpu_batch in loader:
            if require_labels and not cpu_batch["labeled"].all():
                raise ValueError("Validation requires target labels")
            batch = {k: v.to(device) for k, v in cpu_batch.items()}
            scores = model(batch).float().cpu()[cpu_batch["valid"]].numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Model produced nonfinite scores")
            feed_ids = cpu_batch["feed_id"][:, None].expand_as(cpu_batch["item_id"])[cpu_batch["valid"]].numpy()
            item_ids = cpu_batch["item_id"][cpu_batch["valid"]].numpy()
            parts.append(pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids, "score": scores}))
            if require_labels:
                labels.append(pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids,
                                            "target": cpu_batch["target"][cpu_batch["valid"]].numpy()}))
    if not parts:
        raise ValueError("No feeds found")
    predictions = pl.concat(parts).cast({"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
    return predictions, pl.concat(labels) if labels else None


def train_history_attention(data_root, output_dir, config=None) -> dict:
    """Train on official train, select by mean per-feed val NDCG, save model.pt."""
    from avito_recsys.metrics import evaluate_predictions

    config = config if isinstance(config, HistoryAttentionConfig) else HistoryAttentionConfig(**(config or {}))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = _device(config.device)
    base_model = HistoryAttentionRanker(config).to(device)
    model = base_model
    if config.multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        primary = device.index if device.index is not None else torch.cuda.current_device()
        device_ids = [primary, *[i for i in range(torch.cuda.device_count()) if i != primary]]
        model = nn.DataParallel(base_model, device_ids=device_ids)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    train_loader = _loader(data_root, "train", config, True, config.train_feeds)
    val_loader = _loader(data_root, "val", config, False, config.val_feeds)
    history, best_score, best_metrics = [], -float("inf"), None
    started, train_feeds, train_rows = time.perf_counter(), 0, 0
    for epoch in range(config.epochs):
        train_loader.dataset.epoch = epoch
        model.train()
        loss_sum, train_feeds, train_rows = 0.0, 0, 0
        for cpu_batch in train_loader:
            if not cpu_batch["labeled"].all():
                raise ValueError("Training requires target labels")
            batch = {k: v.to(device) for k, v in cpu_batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(batch)
                losses = F.binary_cross_entropy_with_logits(logits, batch["target"], reduction="none")
                # Equal feed weights keep long slates from dominating the loss.
                loss = ((losses * batch["valid"]).sum(dim=1) / batch["valid"].sum(dim=1)).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            count = len(cpu_batch["feed_id"])
            loss_sum += float(loss.detach()) * count
            train_feeds += count
            train_rows += int(cpu_batch["valid"].sum())
        if not train_feeds:
            raise ValueError("Training split is empty")
        predictions, labels = _predict(model, val_loader, device, require_labels=True)
        metrics = evaluate_predictions(predictions, labels)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / train_feeds, **metrics})
        if metrics[config.selection_metric] > best_score:
            best_score, best_metrics = metrics[config.selection_metric], metrics
            torch.save({"model_state": base_model.state_dict(), "config": asdict(config),
                        "epoch": epoch + 1, "metrics": metrics}, output_dir / "model.pt")
            predictions.write_parquet(output_dir / "val_predictions.parquet")
            (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              text=True, capture_output=True, check=False).stdout.strip() or None
    report = {"model": "history_attention", "code_revision": revision,
              "elapsed_seconds": time.perf_counter() - started,
              "train_feeds": train_feeds, "train_rows": train_rows,
              "val_feeds": best_metrics["feeds"], "val_rows": best_metrics["rows"],
              "best_metrics": best_metrics, "config": asdict(config),
              "device": str(device), "gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0}
    (output_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def predict_history_attention(data_root, model_path, split="test", output_path=None,
                              max_feeds=None, device="cpu"):
    """Load a trusted checkpoint and return candidate-aligned Polars predictions."""
    device = _device(device)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    config = HistoryAttentionConfig(**checkpoint["config"])
    model = HistoryAttentionRanker(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    predictions, _ = _predict(model, _loader(data_root, split, config, max_feeds=max_feeds), device)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        predictions.write_parquet(output_path)
    return predictions
