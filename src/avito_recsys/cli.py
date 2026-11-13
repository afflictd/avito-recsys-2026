"""Command-line orchestration; models and heavy frameworks load on demand."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

MODEL_NAMES = ("tabular", "history-attention", "slate-transformer")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avito-recsys", description="Avito ML Cup 2026 ranking pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Audit structure and cross-split overlaps")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--max-feeds", type=_positive_int)
    audit.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    train = commands.add_parser("train", help="Train a model and save validation artifacts")
    train.add_argument("--model", choices=MODEL_NAMES, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path, help="JSON object overriding model defaults")
    predict = commands.add_parser("predict", help="Predict all candidates of the requested split")
    predict.add_argument("--model", choices=MODEL_NAMES, required=True)
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--split", choices=("train", "val", "test"), default="test")
    predict.add_argument("--max-feeds", type=_positive_int)
    predict.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N; tabular inference uses cpu")
    predict.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate flat predictions against flat labels")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    submission = commands.add_parser("submission", help="Validate exact sample key coverage and write submission")
    submission.add_argument("--predictions", type=Path, required=True)
    submission.add_argument("--sample", type=Path, required=True)
    submission.add_argument("--output", type=Path, required=True)
    blend = commands.add_parser("blend", help="Blend complete key-aligned predictions")
    blend.add_argument("--predictions", type=Path, nargs="+", required=True)
    blend.add_argument("--weights", type=float, nargs="+", help="Nonnegative weights; equal by default")
    blend.add_argument("--method", choices=("rank", "score"), default="rank")
    blend.add_argument("--output", type=Path, required=True)
    return parser


def _config(path: Path | None) -> dict:
    if path is None:
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Model config must be a JSON object")
    return value


def _new_path(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {path}")


def _read_predictions(path: Path):
    import polars as pl
    from .metrics import validate_predictions
    return validate_predictions(pl.read_parquet(path))


def _write_predictions(frame, path: Path) -> dict:
    import polars as pl
    from .metrics import validate_predictions
    _new_path(path)
    frame = validate_predictions(frame).with_columns(
        pl.col("feed_id", "item_id").cast(pl.Int32, strict=True),
        pl.col("score").cast(pl.Float32, strict=True),
    )
    validate_predictions(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression="zstd")
    return {"path": str(path), "rows": frame.height}


def _run(args: argparse.Namespace) -> dict:
    if args.command == "audit":
        from .audit import audit_dataset
        from .artifacts import write_json
        _new_path(args.output)
        report = audit_dataset(args.data, splits=args.splits, max_feeds=args.max_feeds)
        write_json(args.output, report)
        return {"path": str(args.output), "splits": list(report["splits"])}
    if args.command == "train":
        config = _config(args.config)
        if args.model == "tabular":
            from .models.tabular import train
        elif args.model == "history-attention":
            from .models.history_attention import train_history_attention as train
        else:
            from .models.slate_transformer import train
        return train(args.data, args.output, config=config)
    if args.command == "predict":
        _new_path(args.output)
        if args.model == "tabular":
            if args.device != "cpu":
                raise ValueError("Tabular inference currently uses CPU; use --device cpu")
            from .models.tabular import predict
            predictions = predict(args.data, args.model_dir, split=args.split, max_feeds=args.max_feeds)
        elif args.model == "history-attention":
            from .models.history_attention import predict_history_attention
            predictions = predict_history_attention(
                args.data, args.model_dir / "model.pt", split=args.split,
                max_feeds=args.max_feeds, device=args.device)
        else:
            from .models.slate_transformer import predict
            predictions = predict(args.data, args.model_dir, split=args.split,
                                  max_feeds=args.max_feeds, device=args.device)
        return _write_predictions(predictions, args.output)
    if args.command == "evaluate":
        import polars as pl
        from .metrics import evaluate_predictions
        from .artifacts import write_json
        _new_path(args.output)
        result = evaluate_predictions(pl.read_parquet(args.predictions), pl.read_parquet(args.labels))
        write_json(args.output, result)
        return result
    if args.command == "submission":
        from .artifacts import write_submission
        return write_submission(_read_predictions(args.predictions), args.sample, args.output)
    if args.command == "blend":
        from .ensemble import blend_predictions
        _new_path(args.output)
        predictions = blend_predictions([_read_predictions(path) for path in args.predictions],
                                        weights=args.weights, method=args.method)
        return _write_predictions(predictions, args.output)
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = _run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        # Include library-specific errors in the concise CLI diagnostic. Interrupts
        # and argparse SystemExit are not Exception subclasses and remain untouched.
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
