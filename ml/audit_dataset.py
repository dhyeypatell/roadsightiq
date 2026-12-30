"""Audit the prepared dataset for leakage, corruption and class support.

Usage: uv run python -m ml.audit_dataset [--overwrite]
Writes artifacts/evaluations/dataset_audit.json and a few label overlays (private, not in Git).
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ml.checkpoints import REPO_ROOT
from ml.reports import ensure_writable, write_report
from ml.taxonomy import PROJECT_CLASSES

DATASET = REPO_ROOT / "data" / "processed" / "bdd100k"
OUTPUT = REPO_ROOT / "artifacts" / "evaluations"
NEAR_DUPLICATE_BITS = 4


def difference_hash(image: Image.Image) -> int:
    """64-bit fingerprint of left-to-right brightness changes; similar images differ in few bits."""
    small = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def read_manifest(dataset: Path, split: str) -> list[dict[str, Any]]:
    text = (dataset / "manifests" / f"{split}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def label_problems(path: Path, expected: int) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    problems = [] if len(lines) == expected else [f"{path.name}: expected {expected} boxes"]
    for line in lines:
        class_id, *numbers = line.split()
        x, y, width, height = map(float, numbers)
        inside = all(
            c - s / 2 >= -1e-5 and c + s / 2 <= 1 + 1e-5 for c, s in ((x, width), (y, height))
        )
        if int(class_id) not in range(len(PROJECT_CLASSES)) or not inside or min(width, height) < 0:
            problems.append(f"{path.name}: invalid line {line!r}")
    return problems


def folder_problems(dataset: Path, split: str, rows: list[dict[str, Any]]) -> list[str]:
    """Training reads whole folders, so a file missing from the manifest could leak data."""
    problems = []
    for folder, key in (("images", "relative_path"), ("labels", "annotation_path")):
        listed = {row[key] for row in rows}
        found = {
            path.relative_to(dataset).as_posix()
            for path in (dataset / folder / split).rglob("*")
            if path.is_file()
        }
        problems += [f"{name}: not in the {split} manifest" for name in sorted(found - listed)]
        problems += [f"{name}: missing file" for name in sorted(listed - found)]
    return problems


def split_summary(dataset: Path, split: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    truth = json.loads((dataset / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    boxes = Counter(a["category_id"] for a in truth["annotations"])
    images = Counter(
        c for _, c in {(a["image_id"], a["category_id"]) for a in truth["annotations"]}
    )
    areas = Counter(
        "small" if a["area"] < 32**2 else "medium" if a["area"] < 96**2 else "large"
        for a in truth["annotations"]
    )
    removed: Counter[str] = Counter()
    for row in rows:
        removed.update(row["removed_labels"])
    return {
        "images": len(rows),
        "boxes": len(truth["annotations"]),
        "class_support": {
            name: {"boxes": boxes[i], "images": images[i]} for i, name in enumerate(PROJECT_CLASSES)
        },
        "person_sources": dict(
            Counter(a["source_category"] for a in truth["annotations"] if a["category_id"] == 3)
        ),
        "box_sizes_coco": dict(areas),
        "occluded_boxes": sum(a["occluded"] is True for a in truth["annotations"]),
        "truncated_boxes": sum(a["truncated"] is True for a in truth["annotations"]),
        "images_without_target_objects": sum(row["boxes"] == 0 for row in rows),
        "removed_labels": dict(removed),
        **{
            key: dict(Counter(str(row[key]) for row in rows).most_common())
            for key in ("time_of_day", "weather", "scene_type")
        },
    }


def audit(dataset: Path, splits: tuple[str, ...] = ("train", "val", "holdout")) -> dict[str, Any]:
    problems: list[str] = []
    prints: list[tuple[str, str, int]] = []
    owners: dict[str, dict[str, set[str]]] = {"sha256": {}, "scene_group": {}}
    summary = {}
    for split in splits:
        rows = read_manifest(dataset, split)
        summary[split] = split_summary(dataset, split, rows)
        problems += folder_problems(dataset, split, rows)
        for row in rows:
            path = dataset / row["relative_path"]
            if not path.is_file() or not (dataset / row["annotation_path"]).is_file():
                continue  # already reported by folder_problems
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                problems.append(f"{row['image_id']}: image hash changed")
            problems += label_problems(dataset / row["annotation_path"], row["boxes"])
            with Image.open(path) as image:
                prints.append((split, row["image_id"], difference_hash(image)))
            for key, seen in owners.items():
                seen.setdefault(row[key], set()).add(split)
    near = [
        {"images": [a[1], b[1]], "splits": [a[0], b[0]]}
        for a, b in combinations(prints, 2)
        if a[0] != b[0] and (a[2] ^ b[2]).bit_count() <= NEAR_DUPLICATE_BITS
    ]
    return {
        "splits": summary,
        "problems": problems,
        "exact_duplicates_across_splits": sum(len(s) > 1 for s in owners["sha256"].values()),
        "groups_across_splits": sum(len(s) > 1 for s in owners["scene_group"].values()),
        "possible_near_duplicates_across_splits": near,
    }


def draw_overlays(dataset: Path, output: Path, count: int = 6) -> None:
    """Draw training labels only: the held-out images stay unseen."""
    output.mkdir(parents=True, exist_ok=True)
    for row in random.Random(0).sample(read_manifest(dataset, "train"), count):
        with Image.open(dataset / row["relative_path"]) as opened:
            image = opened.convert("RGB")
        draw = ImageDraw.Draw(image)
        for line in (dataset / row["annotation_path"]).read_text(encoding="utf-8").splitlines():
            class_id, *numbers = line.split()
            x, y, w, h = (float(n) * s for n, s in zip(numbers, (1280, 720) * 2, strict=True))
            draw.rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), outline="red", width=2)
            draw.text((x - w / 2, y - h / 2 - 12), PROJECT_CLASSES[int(class_id)], fill="yellow")
        image.save(output / f"{row['image_id']}.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing report")
    overwrite = parser.parse_args().overwrite
    report = OUTPUT / "dataset_audit.json"
    ensure_writable(report, overwrite)
    result = audit(DATASET)
    text = json.dumps(result, indent=2)
    write_report(report, text, overwrite)
    draw_overlays(DATASET, OUTPUT / "label_overlays")
    print(text)
    if (
        result["problems"]
        or result["exact_duplicates_across_splits"]
        or result["groups_across_splits"]
    ):
        raise SystemExit("AUDIT FAILED")


if __name__ == "__main__":
    main()
