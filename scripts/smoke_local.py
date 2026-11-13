"""Run all public pipeline stages on tiny synthetic data with resource limits.

No competition data or network access is used. Measured memory is sampled process
tree RSS, not a guarantee about memory requirements on the real dataset.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import psutil

from make_synthetic_data import make_synthetic_data


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stop_tree(process):
    try:
        descendants = process.children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for child in reversed([process, *descendants]):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def command(root, name, arguments, steps, environment, memory_mb, timeout):
    started = time.perf_counter()
    peak = 0
    log = root / f"{name}.log"
    error = None
    with log.open("w", encoding="utf-8") as output:
        child = subprocess.Popen(
            [sys.executable, "-m", "avito_recsys.cli", *map(str, arguments)],
            stdout=output, stderr=subprocess.STDOUT, env=environment,
        )
        process = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                try:
                    memory = sum(p.memory_info().rss for p in [process, *process.children(recursive=True)] if p.is_running())
                    peak = max(peak, memory)
                except psutil.NoSuchProcess:
                    pass
                if peak > memory_mb * 2**20:
                    raise RuntimeError(f"{name} exceeded sampled RSS limit {memory_mb} MiB")
                if time.perf_counter() - started > timeout:
                    raise RuntimeError(f"{name} exceeded timeout {timeout} seconds")
                time.sleep(0.05)
            if child.returncode:
                raise RuntimeError(f"{name} exited {child.returncode}; see {log}")
        except BaseException as exc:
            stop_tree(process)
            error = str(exc)
            raise
        finally:
            child.wait()
            steps.append({
                "step": name, "exit_code": child.returncode,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "sampled_peak_tree_rss_bytes": peak, "error": error,
            })
    print(f"{name}: OK, {steps[-1]['elapsed_seconds']} s, sampled RSS {peak / 2**20:.1f} MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("tabular", "history-attention", "slate-transformer"),
                        default=["tabular", "history-attention", "slate-transformer"])
    parser.add_argument("--memory-limit-mb", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per CLI command")
    args = parser.parse_args()
    if args.memory_limit_mb < 1 or args.timeout < 1:
        parser.error("Resource limits must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "POLARS_MAX_THREADS": "2",
                   "CUDA_VISIBLE_DEVICES": ""}
    report = {
        "synthetic": True, "competition_quality_measured": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "polars", "pyarrow", "catboost", "torch", "kaggle", "psutil")
                     if importlib.util.find_spec(name) is not None},
        "memory_limit_mb_per_command": args.memory_limit_mb,
        "timeout_seconds_per_command": args.timeout,
        "steps": [], "completed": False,
    }
    from avito_recsys.artifacts import code_revision
    report["code_revision"] = code_revision()
    data = root / "synthetic-data"
    report["dataset"] = make_synthetic_data(data)
    import polars as pl
    from avito_recsys.data import flatten_candidates, iter_feeds
    from avito_recsys.metrics import validate_predictions
    labels = root / "val_labels.parquet"
    flatten_candidates(iter_feeds(data, "val")).select("feed_id", "item_id", "target").write_parquet(labels)

    def run(name, *arguments):
        command(root, name, arguments, report["steps"], environment, args.memory_limit_mb, args.timeout)

    predictions = []
    try:
        run("audit", "audit", "--data", data, "--output", root / "audit.json", "--max-feeds", 6)
        for model in dict.fromkeys(args.models):
            settings = ({"iterations": 3, "depth": 2, "thread_count": 2, "verbose": False,
                         "early_stopping_rounds": 2, "use_history": True,
                         "max_train_feeds": 6, "max_val_feeds": 3, "task_type": "CPU"}
                        if model == "tabular" else
                        {"device": "cpu", "epochs": 1, "batch_size": 2, "width": 8,
                         "heads": 2, "dropout": 0.0, "amp": False, "train_feeds": 6, "val_feeds": 3})
            if model == "history-attention":
                settings.update(multi_gpu=False, max_history=16, shuffle_buffer=4)
            elif model == "slate-transformer":
                settings.update(layers=1, data_parallel=False, num_workers=0)
            config = root / f"{model}-config.json"
            write_json(config, settings)
            model_dir = root / model
            run(f"{model}-train", "train", "--model", model, "--data", data,
                "--config", config, "--output", model_dir)
            for split in ("val", "test"):
                run(f"{model}-predict-{split}", "predict", "--model", model,
                    "--data", data, "--model-dir", model_dir, "--split", split,
                    "--output", model_dir / f"{split}_reloaded.parquet")
            run(f"{model}-evaluate", "evaluate", "--predictions", model_dir / "val_reloaded.parquet",
                "--labels", labels, "--output", model_dir / "reloaded_metrics.json")
            test_predictions = model_dir / "test_reloaded.parquet"
            predictions.append(test_predictions)
            submission = model_dir / "submission.parquet"
            run(f"{model}-submission", "submission", "--predictions", test_predictions,
                "--sample", data / "sample_submission.parquet", "--output", submission)
            actual = pl.read_parquet(submission)
            validate_predictions(actual)
            expected = pl.read_parquet(data / "sample_submission.parquet")
            assert actual.schema == {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
            assert actual.select("feed_id", "item_id").sort("feed_id", "item_id").equals(
                expected.select("feed_id", "item_id").sort("feed_id", "item_id"))
            trained = pl.read_parquet(model_dir / "val_predictions.parquet").sort("feed_id", "item_id")
            reloaded = pl.read_parquet(model_dir / "val_reloaded.parquet").sort("feed_id", "item_id")
            import numpy as np
            assert trained.select("feed_id", "item_id").equals(reloaded.select("feed_id", "item_id"))
            np.testing.assert_allclose(trained["score"].to_numpy(), reloaded["score"].to_numpy(), rtol=1e-5, atol=1e-6)
        run("blend", "blend", "--predictions", *predictions, "--output", root / "blend.parquet")
        run("blend-submission", "submission", "--predictions", root / "blend.parquet",
            "--sample", data / "sample_submission.parquet", "--output", root / "blend-submission.parquet")
        report["completed"] = True
    finally:
        write_json(root / "smoke_report.json", report)
    print(f"Synthetic smoke completed. Report: {root / 'smoke_report.json'}")


if __name__ == "__main__":
    main()
