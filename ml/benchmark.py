"""Compare single-image speed of the baseline and fine-tuned runs on validation images.

Usage: uv run python -m ml.benchmark --name <report> [--runs <training run> ...] [--device cuda:0]

Speed on a laptop drifts between moments, so timing one model after the other can make equal models
look different. The models therefore take turns over several rounds, and the spread of the round
medians is reported: a difference smaller than that spread is noise.
"model" is the network call alone. "total" is reading and decoding the JPEG, preparing it, the
network call and converting the boxes. Run it with no other GPU or CPU work in progress.
"""

import argparse
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np

from ml.checkpoints import REPO_ROOT, load_run_spec, load_spec
from ml.evaluate import DATASET, git_revision
from ml.inference import detect_with_timing, load_model, resolve_device
from ml.reports import ensure_writable, write_report

WARMUP_IMAGES = 20
ROUNDS = 6


def summarize(rounds: list[list[float]]) -> dict[str, float]:
    """Percentiles over all images, plus the lowest and highest median of a single round."""
    p50, p95 = np.percentile([value for values in rounds for value in values], [50, 95])
    medians = [median(values) for values in rounds]
    return {
        "p50_ms": round(float(p50), 1),
        "p95_ms": round(float(p95), 1),
        "lowest_round_p50_ms": round(min(medians), 1),
        "highest_round_p50_ms": round(max(medians), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="report file name without extension")
    parser.add_argument("--runs", nargs="*", default=[], help="training runs besides the baseline")
    parser.add_argument("--baseline-imgsz", type=int, help="input size for the baseline")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.images < 50:
        parser.error("use at least 50 images for a stable result")
    output = REPO_ROOT / "artifacts" / "evaluations" / f"{Path(args.name).name}.json"
    ensure_writable(output, args.overwrite)
    device, hardware = resolve_device(args.device)
    images = sorted((DATASET / "images" / "val").glob("*.jpg"))[: args.images]
    if len(images) < args.images:
        raise SystemExit(f"only {len(images)} validation images are available")

    baseline = load_spec()
    if args.baseline_imgsz is not None:
        baseline = replace(baseline, image_size=args.baseline_imgsz)
    specs = [baseline, *(load_run_spec(run) for run in args.runs)]
    models = [(spec, load_model(spec)) for spec in specs]
    for spec, model in models:
        for image in images[:WARMUP_IMAGES]:  # the first calls include one-time setup
            detect_with_timing(model, image, spec, device)
    model_ms: dict[str, list[list[float]]] = {spec.model_version: [] for spec in specs}
    total_ms: dict[str, list[list[float]]] = {spec.model_version: [] for spec in specs}
    for number in range(ROUNDS):
        # Reverse the order every other round, so no model always runs first.
        for spec, model in models if number % 2 == 0 else models[::-1]:
            network, total = [], []
            for image in images:
                started = time.perf_counter()
                network.append(detect_with_timing(model, image, spec, device))
                total.append((time.perf_counter() - started) * 1000)
            model_ms[spec.model_version].append(network)
            total_ms[spec.model_version].append(total)
    import torch

    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "device": device,
        "hardware": hardware,
        "cpu_threads": torch.get_num_threads(),
        "versions": {n: version(n) for n in ("torch", "ultralytics")},
        "batch": 1,
        "images": len(images),
        "rounds": ROUNDS,
        "models": {
            spec.model_version: {
                "checkpoint_sha256": spec.sha256,
                "checkpoint_mb": round(spec.size_bytes / 1e6, 2),
                "image_size": spec.image_size,
                "model": summarize(model_ms[spec.model_version]),
                "total": summarize(total_ms[spec.model_version]),
            }
            for spec in specs
        },
    }
    write_report(output, json.dumps(report, indent=2), args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
