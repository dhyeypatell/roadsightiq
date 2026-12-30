"""Fine-tune the pinned detector on the prepared training split.

Usage: uv run python -m ml.train --name pilot --epochs 1
Weights and reports go to artifacts/finetuned/<name> (private, not in Git).
"""

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from ml.audit_dataset import DATASET, folder_problems, read_manifest
from ml.checkpoints import REPO_ROOT, load_spec
from ml.evaluate import git_revision
from ml.inference import load_model, resolve_device
from ml.prepare_dataset import load_config, verify_prepared_split
from ml.taxonomy import COCO_TO_PROJECT, PROJECT_CLASSES

CONFIG = REPO_ROOT / "ml" / "configs" / "finetune.yaml"
RUNS = REPO_ROOT / "artifacts" / "finetuned"


def training_data(dataset: Path) -> dict[str, Any]:
    """Ultralytics data settings, using COCO's spelling of the class names.

    Ultralytics keeps the pretrained classifier weights of classes whose names match. Our
    "traffic_light" would not match COCO's "traffic light" and would start from random weights.
    """
    coco_name = {project: coco for coco, project in COCO_TO_PROJECT.items()}
    return {
        "path": dataset.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {index: coco_name[name] for index, name in enumerate(PROJECT_CLASSES)},
    }


def verify_training_data(dataset: Path) -> dict[str, str]:
    """Refuse to train on changed files or on files that are not in the manifests."""
    digests = {}
    for split in ("train", "val"):
        problems = folder_problems(dataset, split, read_manifest(dataset, split))
        if problems:
            raise RuntimeError(f"{len(problems)} file problems, first: {problems[0]}")
        digests[split] = verify_prepared_split(dataset, split, load_config(), REPO_ROOT)
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="new folder under artifacts/finetuned")
    parser.add_argument("--epochs", type=int, help="override the configured number of epochs")
    parser.add_argument("--imgsz", type=int, help="override the configured input size")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name may contain only letters, digits, - and _")
    run = RUNS / args.name
    if run.exists():
        raise SystemExit(f"{args.name} already exists; choose a new name")

    settings: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["train"]
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    if args.imgsz is not None:
        if args.imgsz <= 0 or args.imgsz % 32:
            parser.error("--imgsz must be a positive multiple of 32, the model's largest stride")
        settings["imgsz"] = args.imgsz
    digests = verify_training_data(DATASET)
    device, hardware = resolve_device(args.device)
    spec = load_spec()
    model = load_model(spec)
    import torch

    run.mkdir(parents=True)
    data_file = run / "data.yaml"
    data_file.write_text(yaml.safe_dump(training_data(DATASET), sort_keys=False), encoding="utf-8")
    peak = {"reserved_bytes": 0}

    def record_memory(_: Any) -> None:
        if device != "cpu":
            peak["reserved_bytes"] = max(peak["reserved_bytes"], torch.cuda.memory_reserved())

    model.add_callback("on_train_batch_end", record_memory)
    started = time.perf_counter()
    model.train(
        data=str(data_file),
        device=device,
        project=str(run.parent),
        name=run.name,
        exist_ok=True,  # the folder was created just above; an existing run is refused earlier
        **settings,
    )
    elapsed = time.perf_counter() - started

    best = run / "weights" / "best.pt"
    report = {
        "run": args.name,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "start_checkpoint_sha256": spec.sha256,
        "split_sha256": digests,
        "settings": settings,
        "device": device,
        "hardware": hardware,
        "versions": {name: version(name) for name in ("torch", "torchvision", "ultralytics")},
        "total_seconds": round(elapsed, 1),
        "peak_gpu_memory_gib": round(peak["reserved_bytes"] / 2**30, 2),
        "best_checkpoint": {
            "sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
            "size_bytes": best.stat().st_size,
        },
    }
    (run / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":  # required on Windows, where data-loader workers re-import this file
    main()
