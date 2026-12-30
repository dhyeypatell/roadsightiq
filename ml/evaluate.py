"""Evaluate the pretrained baseline or a fine-tuned run.

Usage:
  uv run python -m ml.evaluate                       # baseline on val
  uv run python -m ml.evaluate --run <training run>  # fine-tuned model on val
The held-out split also needs --final: it is only for the one comparison made after the model and
the confidence threshold have been chosen on val.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ml.bdd import HEIGHT, WIDTH
from ml.checkpoints import REPO_ROOT, CheckpointSpec, load_run_spec, load_spec
from ml.inference import detect_and_count_invalid, load_model, resolve_device
from ml.metrics import average_precision, confidence_sweep, precision_recall
from ml.prepare_dataset import load_config, verify_prepared_split
from ml.reports import ensure_writable, write_report

DATASET = REPO_ROOT / "data" / "processed" / "bdd100k"
# AP needs the whole precision-recall curve, so evaluation keeps very low scores too.
AP_CONFIDENCE_FLOOR = 0.001
OPERATING_CONFIDENCE = 0.25
MIN_CONDITION_IMAGES = 30


def predict_split(
    model: Any, spec: CheckpointSpec, truth: dict[str, Any], folder: Path, device: str
) -> tuple[list[dict[str, Any]], int]:
    """Return COCO-style predictions and the number of invalid boxes that were dropped."""
    low = replace(spec, candidate_threshold=AP_CONFIDENCE_FLOOR)
    results = []
    invalid = 0
    for image in truth["images"]:
        detections, dropped = detect_and_count_invalid(
            model, folder / image["file_name"], low, device
        )
        invalid += dropped
        for found in detections:
            x_min, y_min, x_max, y_max = found.box
            results.append(
                {
                    "image_id": image["id"],
                    "category_id": found.class_id,
                    "score": found.confidence,
                    "bbox": [
                        x_min * WIDTH,
                        y_min * HEIGHT,
                        (x_max - x_min) * WIDTH,
                        (y_max - y_min) * HEIGHT,
                    ],
                }
            )
    return results, invalid


def by_condition(
    truth: dict[str, Any], predictions: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    """AP for each condition; small groups get a count only, because AP would be mostly noise."""
    counts = Counter(str(image[key]) for image in truth["images"])
    report: dict[str, dict[str, Any]] = {}
    for value, count in counts.most_common():
        if count < MIN_CONDITION_IMAGES:
            report[value] = {"images": count, "map_50_95": None, "note": "too few images"}
        else:
            ids = [image["id"] for image in truth["images"] if str(image[key]) == value]
            report[value] = average_precision(truth, predictions, ids)
    return report


def git_revision() -> str:
    """The current commit, or "unknown" without one: a finished run must still be saved."""

    def run(*command: str) -> str:
        return subprocess.run(
            ["git", *command], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run", help="training run under artifacts/finetuned; omit for baseline")
    parser.add_argument("--split", choices=("val", "holdout"), default="val")
    parser.add_argument("--final", action="store_true", help="confirm the one held-out evaluation")
    parser.add_argument("--imgsz", type=int, help="input size; default is the model's own")
    parser.add_argument("--confidence", type=float, default=OPERATING_CONFIDENCE)
    parser.add_argument("--name", help="report file name without extension")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing report")
    args = parser.parse_args()
    if args.split == "holdout" and not args.final:
        parser.error("the held-out split needs --final; use it only for a final comparison")
    model_id = "finetuned" if args.run else "baseline"
    name = Path(args.name or f"{args.run or 'baseline'}_{args.split}").name
    output = REPO_ROOT / "artifacts" / "evaluations" / f"{name}.json"
    predictions_file = output.with_name(f"{name}_predictions.json")
    for path in (output, predictions_file):
        ensure_writable(path, args.overwrite)
    device, hardware = resolve_device(args.device)
    config = load_config()
    split_sha256 = verify_prepared_split(DATASET, args.split, config, REPO_ROOT)
    truth_path = DATASET / "annotations" / f"{args.split}.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    spec = load_run_spec(args.run) if args.run else load_spec()
    if args.imgsz is not None:  # compared models must receive the same preprocessing
        spec = replace(spec, image_size=args.imgsz)
    predictions, invalid = predict_split(
        load_model(spec), spec, truth, DATASET / "images" / args.split, device
    )
    report = {
        "model_id": model_id,
        "model_version": spec.model_version,
        "checkpoint_sha256": spec.sha256,
        "split": args.split,
        "split_sha256": split_sha256,
        "split_seed": config["seed"],
        "ground_truth_sha256": hashlib.sha256(truth_path.read_bytes()).hexdigest(),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "device": device,
        "hardware": hardware,
        "versions": {n: version(n) for n in ("torch", "ultralytics", "pycocotools")},
        "settings": {
            "image_size": spec.image_size,
            "ap_confidence_floor": AP_CONFIDENCE_FLOOR,
            "ap_max_detections_per_image": 100,
            "operating_confidence": args.confidence,
            "operating_iou": 0.5,
        },
        "invalid_boxes_dropped": invalid,
        "average_precision": average_precision(truth, predictions),
        "operating_point": precision_recall(truth, predictions, args.confidence),
        "conditions": {
            key: by_condition(truth, predictions, key)
            for key in ("time_of_day", "weather", "scene")
        },
    }
    if args.split == "val":  # thresholds may only be chosen on validation data
        report["confidence_sweep"] = confidence_sweep(truth, predictions)
    write_report(output, json.dumps(report, indent=2), args.overwrite)
    write_report(predictions_file, json.dumps(predictions), args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
