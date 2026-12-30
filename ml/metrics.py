"""Detection metrics: COCO average precision, plus precision/recall at one operating point."""

import contextlib
import io
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from ml.geometry import Box, iou
from ml.taxonomy import PROJECT_CLASSES


def match_counts(
    predictions: Sequence[tuple[float, Box]], truths: Sequence[Box], threshold: float = 0.5
) -> tuple[int, int, int]:
    """Return (true positives, false positives, false negatives) for one image and class.

    Predictions are taken from most to least confident, and each true box matches only once,
    so a second box on the same object counts as a false positive.
    """
    unmatched = list(truths)
    hits = 0
    for _, box in sorted(predictions, key=lambda item: -item[0]):
        overlaps = [iou(box, truth) for truth in unmatched]
        if overlaps and max(overlaps) >= threshold:
            unmatched.pop(overlaps.index(max(overlaps)))
            hits += 1
    return hits, len(predictions) - hits, len(unmatched)


def corners(bbox: Sequence[float]) -> Box:
    x, y, width, height = bbox
    return (x, y, x + width, y + height)


def precision_recall(
    truth: dict[str, Any], predictions: list[dict[str, Any]], confidence: float
) -> dict[str, dict[str, float | int | None]]:
    true_boxes: dict[tuple[int, int], list[Box]] = {}
    found: dict[tuple[int, int], list[tuple[float, Box]]] = {}
    for item in truth["annotations"]:
        key = (item["image_id"], item["category_id"])
        true_boxes.setdefault(key, []).append(corners(item["bbox"]))
    for item in predictions:
        if item["score"] >= confidence:
            key = (item["image_id"], item["category_id"])
            found.setdefault(key, []).append((item["score"], corners(item["bbox"])))
    totals: dict[int, Counter[str]] = {i: Counter() for i in range(len(PROJECT_CLASSES))}
    for key in true_boxes.keys() | found.keys():
        tp, fp, fn = match_counts(found.get(key, []), true_boxes.get(key, []))
        totals[key[1]].update(tp=tp, fp=fp, fn=fn)

    def row(c: Counter[str]) -> dict[str, float | int | None]:
        return {
            "precision": c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None,
            "recall": c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None,
            "tp": c["tp"],
            "fp": c["fp"],
            "fn": c["fn"],
        }

    overall: Counter[str] = Counter()
    for counts in totals.values():
        overall.update(counts)
    return {"all": row(overall), **{PROJECT_CLASSES[i]: row(c) for i, c in totals.items()}}


def confidence_sweep(
    truth: dict[str, Any], predictions: list[dict[str, Any]]
) -> list[dict[str, float]]:
    """Overall precision, recall and F1 at confidence 0.05, 0.10, ... 0.90."""
    rows = []
    for step in range(1, 19):
        confidence = step / 20
        overall = precision_recall(truth, predictions, confidence)["all"]
        precision, recall = overall["precision"] or 0.0, overall["recall"] or 0.0
        total = precision + recall
        rows.append(
            {
                "confidence": confidence,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / total if total else 0.0,
            }
        )
    return rows


def average_precision(
    truth: dict[str, Any], predictions: list[dict[str, Any]], image_ids: list[int] | None = None
) -> dict[str, Any]:
    """COCO AP. Classes without true boxes are null and are left out of the mean."""
    ids = image_ids if image_ids is not None else [image["id"] for image in truth["images"]]
    selected = set(ids)
    support = Counter(a["category_id"] for a in truth["annotations"] if a["image_id"] in selected)
    kept = [p for p in predictions if p["image_id"] in selected]

    def score(values: Any) -> float | None:
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else None

    if kept and support:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        with contextlib.redirect_stdout(io.StringIO()):
            reference = COCO()
            reference.dataset = truth
            reference.createIndex()
            evaluation = COCOeval(reference, reference.loadRes(kept), "bbox")
            evaluation.params.imgIds = ids
            evaluation.evaluate()
            evaluation.accumulate()
        # Axes: IoU threshold, recall, class, object size (0 = all), max detections (2 = 100).
        table = evaluation.eval["precision"][:, :, :, 0, 2]
    else:
        table = np.zeros((10, 101, len(PROJECT_CLASSES)))
        table[:, :, [i for i in range(len(PROJECT_CLASSES)) if not support[i]]] = -1
    return {
        "images": len(ids),
        "map_50_95": score(table),
        "map_50": score(table[0]),
        "per_class": {
            name: {
                "ap_50_95": score(table[:, :, i]),
                "ap_50": score(table[0, :, i]),
                "boxes": support[i],
            }
            for i, name in enumerate(PROJECT_CLASSES)
        },
    }
