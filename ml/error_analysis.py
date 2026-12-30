"""Group the misses and false positives of a saved evaluation.

Usage: uv run python -m ml.error_analysis <report>
"""

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

from ml.evaluate import DATASET
from ml.geometry import Box, iou
from ml.metrics import corners
from ml.reports import ensure_writable, write_report
from ml.taxonomy import PROJECT_CLASSES
from ml.uncertainty import REPORTS


def size_group(area: float) -> str:
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def analyze(
    truth: dict[str, Any], predictions: list[dict[str, Any]], confidence: float
) -> dict[str, Any]:
    """Match as in ml.metrics (IoU 0.5, most confident first), then describe what is left."""
    objects: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in truth["annotations"]:
        objects[item["image_id"]].append(item)
    found: set[int] = set()
    causes: Counter[str] = Counter()
    confusions: Counter[str] = Counter()
    kept = sorted((p for p in predictions if p["score"] >= confidence), key=lambda p: -p["score"])
    leftovers: list[tuple[dict[str, Any], Box]] = []
    for item in kept:
        box = corners(item["bbox"])
        overlaps = [
            (iou(box, corners(t["bbox"])), t["id"])
            for t in objects[item["image_id"]]
            if t["category_id"] == item["category_id"] and t["id"] not in found
        ]
        best, identity = max(overlaps, key=lambda pair: pair[0], default=(0.0, 0))
        if best >= 0.5:
            found.add(identity)
        else:
            leftovers.append((item, box))
    for item, box in leftovers:
        near = [(iou(box, corners(t["bbox"])), t) for t in objects[item["image_id"]]]
        same = max((o for o, t in near if t["category_id"] == item["category_id"]), default=0.0)
        other, label = max(
            ((o, t["category_id"]) for o, t in near if t["category_id"] != item["category_id"]),
            default=(0.0, -1),
        )
        if same >= 0.5:
            causes["second box on an object already found"] += 1
        elif other >= 0.5:
            causes["wrong class"] += 1
            pair = f"{PROJECT_CLASSES[label]} reported as {PROJECT_CLASSES[item['category_id']]}"
            confusions[pair] += 1
        elif same >= 0.1:
            causes["poorly placed box"] += 1
        else:
            causes["no labeled object there"] += 1

    def recall(key: Any) -> dict[str, dict[str, float | int]]:
        total: Counter[str] = Counter()
        hits: Counter[str] = Counter()
        for item in truth["annotations"]:
            total[key(item)] += 1
            hits[key(item)] += item["id"] in found
        return {k: {"objects": n, "recall": hits[k] / n} for k, n in total.most_common()}

    return {
        "confidence": confidence,
        "recall_by_size": recall(lambda t: size_group(t["area"])),
        "recall_by_occlusion": recall(lambda t: "occluded" if t["occluded"] else "not occluded"),
        "recall_by_person_source": {
            k: v
            for k, v in recall(lambda t: t["source_category"]).items()
            if k in ("person", "rider")
        },
        "false_positive_causes": dict(causes.most_common()),
        "class_confusions": dict(confusions.most_common(8)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = REPORTS / f"{args.report}_errors.json"
    ensure_writable(output, args.overwrite)
    report = json.loads((REPORTS / f"{args.report}.json").read_text(encoding="utf-8"))
    predictions = json.loads((REPORTS / f"{args.report}_predictions.json").read_text("utf-8"))
    truth = json.loads((DATASET / "annotations" / f"{report['split']}.json").read_text("utf-8"))
    result = analyze(truth, predictions, report["settings"]["operating_confidence"])
    write_report(output, json.dumps(result, indent=2), args.overwrite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
