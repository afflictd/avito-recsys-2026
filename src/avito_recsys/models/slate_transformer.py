"""Permutation-equivariant candidate-set Transformer; torch is optional."""

from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


DEFAULT_CONFIG = {
    "device": "cpu", "epochs": 5, "batch_size": 16, "width": 64,
    "layers": 2, "heads": 4, "dropout": 0.1, "category_width": 8,
    "learning_rate": 0.001, "weight_decay": 0.0001, "seed": 42,
    "train_feeds": None, "val_feeds": None, "amp": False,
    "data_parallel": False, "num_workers": 0, "selection_metric": "ndcg",
}


def _require_torch():
    if torch is None:
        raise ImportError("Slate Transformer requires the optional torch dependency.")


def _normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _category_mapping(categories):
    """Map all nonzero signed category codes to positive embedding indices."""
    return {
        category: index + 1
        for index, category in enumerate(sorted({int(value) for value in categories} - {0}))
    }


def _parallel_device_ids(primary, visible_count):
    """Place the chosen CUDA primary first, independently of physical GPU IDs."""
    if visible_count < 2:
        raise ValueError("data_parallel requires at least two visible CUDA GPUs.")
    if not 0 <= primary < visible_count:
        raise ValueError("Primary CUDA device is outside the visible device range.")
    return [primary, *[index for index in range(visible_count) if index != primary]]


class SlateDataset:
    """Compact candidate metadata in RAM; item vectors stay in split-local memmap.

    Training builds a category mapping. Pass that exact mapping for val/test, where
    unseen categories map to zero. Histories, target-free test data, and pos are
    never used as model features.
    """

    def __init__(self, data_root, split, category_mapping=None, max_feeds=None):
        _require_torch()
        from avito_recsys.data import EmbeddingStore, iter_feeds

        self.embeddings = EmbeddingStore(data_root, split)
        self.feeds = []
        categories_seen = set()
        for feed in iter_feeds(data_root, split, max_feeds=max_feeds):
            count = len(feed["item_id"])
            if count == 0:
                raise ValueError("A slate must contain at least one candidate.")
            item = {
                "feed_id": int(feed["feed_id"]),
                "item_id": np.asarray(feed["item_id"], dtype=np.int32),
                "indices": np.asarray(feed["item_id__embedding_idx"], dtype=np.int32),
                "category": np.asarray(feed["category_id"], dtype=np.int16),
                "floats": np.stack([feed[f"f{i}"] for i in range(1, 6)], axis=1).astype(np.float32),
                "user": _normalize(np.asarray(feed["user_embedding"], dtype=np.float32)),
                "target": np.asarray(feed["target"], dtype=np.float32) if "target" in feed else None,
            }
            for name in ("indices", "category", "floats"):
                if len(item[name]) != count:
                    raise ValueError(f"Misaligned candidate field: {name}")
            if item["user"].shape != (128,):
                raise ValueError("Expected a 128-dimensional user embedding.")
            if item["target"] is not None and len(item["target"]) != count:
                raise ValueError("Misaligned target array.")
            categories_seen.update(int(x) for x in item["category"])
            self.feeds.append(item)
        if not self.feeds:
            raise ValueError(f"No feeds in {split}.")
        if category_mapping is None:
            self.category_mapping = _category_mapping(categories_seen)
        else:
            self.category_mapping = {int(k): int(v) for k, v in category_mapping.items()}
        self.rows = sum(len(x["item_id"]) for x in self.feeds)

    def __len__(self):
        return len(self.feeds)

    def __getitem__(self, index):
        feed = self.feeds[index]
        items = self.embeddings.lookup(feed["indices"])
        features = np.concatenate((
            feed["floats"], _normalize(items),
            (feed["indices"] == -1).astype(np.float32)[:, None],
        ), axis=1)
        categories = np.asarray([
            self.category_mapping.get(int(x), 0) for x in feed["category"]
        ], dtype=np.int64)
        return {
            "features": torch.from_numpy(features),
            "categories": torch.from_numpy(categories),
            "user": torch.from_numpy(feed["user"]),
            "target": torch.from_numpy(feed["target"]) if feed["target"] is not None else None,
            "feed_id": feed["feed_id"], "item_id": feed["item_id"],
        }


def collate_feeds(feeds):
    """Pad complete slates; True padding entries are excluded from loss/metrics."""
    _require_torch()
    if not feeds:
        raise ValueError("Cannot collate an empty batch.")
    from torch.nn.utils.rnn import pad_sequence

    lengths = torch.tensor([len(x["features"]) for x in feeds])
    has_targets = [x["target"] is not None for x in feeds]
    if any(has_targets) and not all(has_targets):
        raise ValueError("A batch cannot mix labeled and unlabeled feeds.")
    return {
        "features": pad_sequence([x["features"] for x in feeds], batch_first=True),
        "categories": pad_sequence([x["categories"] for x in feeds], batch_first=True),
        "users": torch.stack([x["user"] for x in feeds]),
        "padding": torch.arange(int(lengths.max()))[None, :] >= lengths[:, None],
        "targets": pad_sequence([x["target"] for x in feeds], batch_first=True) if all(has_targets) else None,
        "lengths": lengths, "feed_ids": [x["feed_id"] for x in feeds],
        "item_ids": [x["item_id"] for x in feeds],
    }


class SlateTransformer(nn.Module if nn is not None else object):
    """One user token and candidate tokens, with no candidate-position features."""

    def __init__(self, num_categories, width=64, layers=2, heads=4, dropout=0.1, category_width=8):
        _require_torch()
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads.")
        self.category = nn.Embedding(num_categories + 1, category_width, padding_idx=0)
        self.candidate = nn.Linear(134 + category_width, width)
        self.user = nn.Linear(128, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.score = nn.Linear(width, 1)

    def forward(self, features, categories, users, padding):
        candidates = self.candidate(torch.cat((features, self.category(categories)), dim=-1))
        tokens = torch.cat((self.user(users)[:, None, :], candidates), dim=1)
        user_padding = torch.zeros((len(features), 1), dtype=torch.bool, device=padding.device)
        mask = torch.cat((user_padding, padding), dim=1)
        return self.score(self.encoder(tokens, src_key_padding_mask=mask)[:, 1:]).squeeze(-1)


def _model_config(config):
    return {key: config[key] for key in ("width", "layers", "heads", "dropout", "category_width")}


def _device(config):
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu and cuda.")
    return device


def _move(batch, device):
    return [batch[key].to(device) for key in ("features", "categories", "users", "padding")]


def _predictions(model, dataset, loader, device):
    import polars as pl

    model.eval()
    feed_ids, item_ids, scores = [], [], []
    with torch.inference_mode():
        for batch in loader:
            values = model(*_move(batch, device)).float().cpu().numpy()
            for index, count in enumerate(batch["lengths"].tolist()):
                feed_ids.extend([batch["feed_ids"][index]] * count)
                item_ids.extend(batch["item_ids"][index].tolist())
                scores.extend(values[index, :count].tolist())
    frame = pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids, "score": scores}).cast({
        "feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32,
    })
    if frame.height != dataset.rows:
        raise RuntimeError("Prediction coverage does not match candidate count.")
    return frame


def _labels(dataset):
    import polars as pl

    if any(x["target"] is None for x in dataset.feeds):
        raise ValueError("Training and validation require target labels.")
    return pl.DataFrame({
        "feed_id": [feed["feed_id"] for feed in dataset.feeds for _ in feed["item_id"]],
        "item_id": np.concatenate([feed["item_id"] for feed in dataset.feeds]),
        "target": np.concatenate([feed["target"] for feed in dataset.feeds]),
    }).cast({"feed_id": pl.Int32, "item_id": pl.Int32, "target": pl.Int8})


def train(data_root, output_dir, config=None):
    """Train on train, select by equal-feed validation NDCG, save best checkpoint.

    No training is invoked on import. Existing output directories are rejected to
    keep experiments separate. Raw logits are saved as ranking scores.
    """
    _require_torch()
    from torch.utils.data import DataLoader
    from avito_recsys.metrics import evaluate_predictions

    settings = {**DEFAULT_CONFIG, **(config or {})}
    if settings["selection_metric"] not in {"ndcg", "ndcg_at_10", "ndcg_at_30"}:
        raise ValueError("selection_metric must be ndcg, ndcg_at_10, or ndcg_at_30.")
    if settings["epochs"] < 1 or settings["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive.")
    device = _device(settings)
    if settings["data_parallel"] and (device.type != "cuda" or torch.cuda.device_count() < 2):
        raise ValueError("data_parallel requires at least two visible CUDA GPUs.")
    parallel_ids = None
    if settings["data_parallel"]:
        primary = device.index if device.index is not None else torch.cuda.current_device()
        parallel_ids = _parallel_device_ids(primary, torch.cuda.device_count())
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(settings, indent=2))
    started = time.monotonic()
    training = SlateDataset(data_root, "train", max_feeds=settings["train_feeds"])
    validation = SlateDataset(data_root, "val", training.category_mapping, settings["val_feeds"])
    if any(x["target"] is None for x in training.feeds):
        raise ValueError("Training requires target labels.")
    labels = _labels(validation)
    model = SlateTransformer(len(training.category_mapping), **_model_config(settings)).to(device)
    base_model = model
    if settings["data_parallel"]:
        model = nn.DataParallel(model, device_ids=parallel_ids, output_device=parallel_ids[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    amp_enabled = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    loader_options = {
        "batch_size": settings["batch_size"], "collate_fn": collate_feeds,
        "num_workers": settings["num_workers"], "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(training, shuffle=True, **loader_options)
    val_loader = DataLoader(validation, shuffle=False, **loader_options)
    best, history = -float("inf"), []
    best_metrics = None
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss, candidates = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            features, categories, users, padding = _move(batch, device)
            targets = batch["targets"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled, dtype=torch.float16):
                logits = model(features, categories, users, padding)
                loss = nn.functional.binary_cross_entropy_with_logits(logits[~padding], targets[~padding])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            count = int((~padding).sum())
            total_loss += float(loss.detach()) * count
            candidates += count
        predicted = _predictions(model, validation, val_loader, device)
        quality = evaluate_predictions(predicted, labels)
        if not all(np.isfinite(quality[name]) for name in ("ndcg", "ndcg_at_10", "ndcg_at_30")):
            raise RuntimeError("Non-finite validation metric.")
        history.append({"epoch": epoch, "train_logloss": total_loss / candidates, **quality})
        if quality[settings["selection_metric"]] > best:
            best = quality[settings["selection_metric"]]
            best_metrics = {"epoch": epoch, **quality}
            torch.save({
                "state_dict": {key: value.detach().cpu() for key, value in base_model.state_dict().items()},
                "category_mapping": training.category_mapping, "model_config": _model_config(settings),
                "num_categories": len(training.category_mapping), "epoch": epoch,
            }, output / "model.pt")
            predicted.write_parquet(output / "val_predictions.parquet")
            (output / "metrics.json").write_text(json.dumps(best_metrics, indent=2))
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        revision = None
    run = {
        "model": "slate_transformer", "code_revision": revision, "config": settings,
        "train_feeds": len(training), "train_rows": training.rows,
        "val_feeds": len(validation), "val_rows": validation.rows,
        "elapsed_seconds": time.monotonic() - started, "best_metrics": best_metrics,
        "history": history, "device": str(device),
    }
    (output / "run.json").write_text(json.dumps(run, indent=2))
    return run


def predict(data_root, model_dir, split="test", max_feeds=None, device="cpu", batch_size=16):
    """Load saved architecture/category mapping and score all selected candidates."""
    _require_torch()
    from torch.utils.data import DataLoader

    destination = _device({"device": device})
    checkpoint = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=True)
    dataset = SlateDataset(data_root, split, checkpoint["category_mapping"], max_feeds)
    model = SlateTransformer(checkpoint["num_categories"], **checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(destination)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_feeds)
    return _predictions(model, dataset, loader, destination)
