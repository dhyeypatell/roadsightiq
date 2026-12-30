"""Read BDD100K 2018 per-image label files and convert their boxes to project classes."""

import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ml.geometry import Box
from ml.taxonomy import bdd_category_to_project_id

WIDTH, HEIGHT = 1280, 720
IMAGE_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{8}")


@dataclass(frozen=True)
class LabeledBox:
    class_id: int
    source_category: str
    box: Box  # pixels, clipped to the image
    occluded: bool | None
    truncated: bool | None


@dataclass(frozen=True)
class LabeledImage:
    image_id: str
    official_split: str
    weather: str | None
    scene: str | None
    time_of_day: str | None
    boxes: tuple[LabeledBox, ...]
    removed: Counter[str] = field(default_factory=Counter)

    @property
    def group(self) -> str:
        """Images sharing this ID prefix may come from the same drive, so keep them together."""
        return self.image_id.split("-")[0]


def _known(value: str | None) -> str | None:
    return None if value in (None, "undefined") else value


def parse_label(document: dict[str, Any], official_split: str) -> LabeledImage:
    image_id = document["name"]
    if not IMAGE_ID.fullmatch(image_id):  # IDs become file names, so never trust them
        raise ValueError(f"Unexpected image ID: {image_id!r}")
    if len(document["frames"]) != 1:
        raise ValueError(f"{image_id}: expected one labeled frame")

    boxes: list[LabeledBox] = []
    seen: set[tuple[int, Box]] = set()
    removed: Counter[str] = Counter()
    for item in document["frames"][0]["objects"]:
        if "box2d" not in item:  # lanes and drivable areas
            continue
        class_id = bdd_category_to_project_id(item["category"])
        if class_id is None:
            removed["excluded_category"] += 1
            continue
        raw = item["box2d"]
        box = (
            max(0.0, float(raw["x1"])),
            max(0.0, float(raw["y1"])),
            min(float(WIDTH), float(raw["x2"])),
            min(float(HEIGHT), float(raw["y2"])),
        )
        if not (box[0] < box[2] and box[1] < box[3]):  # also catches NaN
            removed["zero_area"] += 1
        elif (class_id, box) in seen:
            removed["exact_duplicate"] += 1
        else:
            seen.add((class_id, box))
            attributes = item.get("attributes", {})
            boxes.append(
                LabeledBox(
                    class_id,
                    item["category"],
                    box,
                    attributes.get("occluded"),
                    attributes.get("truncated"),
                )
            )
    attributes = document["attributes"]
    return LabeledImage(
        image_id,
        official_split,
        _known(attributes.get("weather")),
        _known(attributes.get("scene")),
        _known(attributes.get("timeofday")),
        tuple(boxes),
        removed,
    )


def read_labels(archive: Path, official_splits: set[str]) -> Iterator[LabeledImage]:
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            parts = name.split("/")
            if name.endswith(".json") and parts[-2] in official_splits:
                yield parse_label(json.loads(bundle.read(name)), parts[-2])


def to_yolo_line(item: LabeledBox) -> str:
    """YOLO format: class, then box center and size as fractions of the image."""
    x_min, y_min, x_max, y_max = item.box
    values = (
        (x_min + x_max) / 2 / WIDTH,
        (y_min + y_max) / 2 / HEIGHT,
        (x_max - x_min) / WIDTH,
        (y_max - y_min) / HEIGHT,
    )
    return " ".join([str(item.class_id), *(f"{value:.6f}" for value in values)])
