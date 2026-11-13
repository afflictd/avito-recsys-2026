"""Prepare a private T4 x2 smoke job locally; never upload or start a run.

Without --data-source the notebook generates tiny synthetic data on Kaggle.
With --data-source it uses the supplied private dataset and official temporal val.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re

from build_kaggle_bundle import build


def slug(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,49}", value):
        raise ValueError("Use a lowercase Kaggle slug with 3..50 letters, digits or hyphens")
    return value


def prepare(output, owner, *, data_source=None, data_subdir="competition",
            model="history-attention", root=None):
    if not re.fullmatch(r"[a-zA-Z0-9_]{3,50}", owner):
        raise ValueError("Invalid Kaggle username")
    if model not in {"tabular", "history-attention", "slate-transformer"}:
        raise ValueError("Unsupported model")
    subdir = PurePosixPath(data_subdir)
    if subdir.is_absolute() or ".." in subdir.parts or "\\" in data_subdir or ":" in data_subdir:
        raise ValueError("data-subdir must stay inside the Kaggle dataset")
    data_slug = None
    if data_source is not None:
        parts = data_source.split("/")
        if len(parts) != 2 or not re.fullmatch(r"[a-zA-Z0-9_]{3,50}", parts[0]):
            raise ValueError("data-source must be owner/dataset-slug")
        data_slug = slug(parts[1])
    root = Path(root or Path(__file__).resolve().parents[1])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    code_dir, kernel_dir = output / "code-dataset", output / "kernel"
    code_dir.mkdir()
    kernel_dir.mkdir()
    code_id = f"{owner}/avito-recsys-code"
    build(code_dir / "avito-recsys-2026.bundle", root=root)
    metadata = {"title": "Avito Recsys Code", "id": code_id, "licenses": [{"name": "other"}]}
    (code_dir / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    notebook = json.loads((root / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    cell = notebook["cells"][1]
    source = "".join(cell["source"])
    source = source.replace('/kaggle/input/avito-code/', '/kaggle/input/avito-recsys-code/')
    if data_source:
        source = source.replace('/kaggle/input/avito-competition/competition',
                                str(PurePosixPath('/kaggle/input') / data_slug / subdir))
    else:
        source = source.replace('SYNTHETIC_SMOKE = False', 'SYNTHETIC_SMOKE = True')
    source = source.replace('MODEL = "history-attention"', f'MODEL = "{model}"')
    cell["source"] = source.splitlines(keepends=True)
    (kernel_dir / "kaggle_train.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": f"{owner}/avito-{model}-smoke", "title": f"Avito {model} smoke",
        "code_file": "kaggle_train.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [code_id] + ([data_source] if data_source else []),
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"output": str(output), "synthetic": data_source is None, "kernel": metadata["id"],
            "accelerator": "NvidiaTeslaT4", "uploaded": False, "executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-source", help="Existing private dataset: owner/slug")
    parser.add_argument("--data-subdir", default="competition")
    parser.add_argument("--model", choices=("tabular", "history-attention", "slate-transformer"), default="history-attention")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.owner, data_source=args.data_source,
                             data_subdir=args.data_subdir, model=args.model), indent=2))


if __name__ == "__main__":
    main()
