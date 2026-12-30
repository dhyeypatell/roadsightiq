"""Build the approved BDD100K subset: frozen splits, YOLO labels, COCO ground truth, manifests.

Usage:
  uv run python -m ml.prepare_dataset --splits-only   # only check that the frozen splits reproduce
  uv run python -m ml.prepare_dataset                 # verify archives and write the dataset
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from ml.bdd import HEIGHT, WIDTH, LabeledImage, parse_label, read_labels, to_yolo_line
from ml.checkpoints import REPO_ROOT
from ml.splits import SplitRequest, select_splits, split_digest
from ml.taxonomy import PROJECT_CLASSES

CONFIG = REPO_ROOT / "ml" / "configs" / "dataset.yaml"
LOCK = REPO_ROOT / "ml" / "configs" / "split_lock.json"


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config


def verify_archive(entry: dict[str, Any], root: Path) -> Path:
    path = root / str(entry["path"])
    if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
        raise RuntimeError(f"{path.name} is missing or incomplete")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise RuntimeError(f"{path.name}: SHA-256 mismatch, found {digest}")
    return path


def build_splits(config: dict[str, Any], root: Path) -> dict[str, list[LabeledImage]]:
    labels = verify_archive(config["archives"]["labels"], root)
    requests = {name: SplitRequest(**values) for name, values in config["splits"].items()}
    pool = read_labels(labels, {request.official_split for request in requests.values()})
    return select_splits(pool, requests, config["seed"])


def check_lock(splits: dict[str, list[LabeledImage]], lock: Path, create: bool = False) -> None:
    """Splits must match the frozen lock. A missing lock is an error unless create is set."""
    current = {
        name: {"images": len(images), "sha256": split_digest(images)}
        for name, images in splits.items()
    }
    if not lock.exists():
        if not create:
            raise RuntimeError(
                f"{lock.name} is missing. Restore it from Git; do not regenerate it."
            )
        lock.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif json.loads(lock.read_text(encoding="utf-8")) != current:
        raise RuntimeError(f"Splits differ from the frozen {lock.name}; it was not changed")


def coco_ground_truth(images: list[LabeledImage]) -> dict[str, Any]:
    """COCO JSON for evaluation. Category IDs equal the zero-based project IDs."""
    annotations: list[dict[str, Any]] = []
    for image_index, image in enumerate(images, start=1):
        for item in image.boxes:
            x_min, y_min, x_max, y_max = item.box
            width, height = x_max - x_min, y_max - y_min
            annotations.append(
                {
                    # COCOeval treats annotation ID 0 as "unmatched", so IDs start at 1.
                    "id": len(annotations) + 1,
                    "image_id": image_index,
                    "category_id": item.class_id,
                    "bbox": [x_min, y_min, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                    "source_category": item.source_category,
                    "occluded": item.occluded,
                    "truncated": item.truncated,
                }
            )
    return {
        "images": [
            {
                "id": index,
                "file_name": f"{image.image_id}.jpg",
                "width": WIDTH,
                "height": HEIGHT,
                "weather": image.weather,
                "scene": image.scene,
                "time_of_day": image.time_of_day,
            }
            for index, image in enumerate(images, start=1)
        ],
        "annotations": annotations,
        "categories": [{"id": i, "name": name} for i, name in enumerate(PROJECT_CLASSES)],
    }


def verify_prepared_split(
    dataset: Path, split: str, config: dict[str, Any], root: Path, lock: Path = LOCK
) -> str:
    """Check a prepared split against the frozen lock and return its digest.

    Ground truth is rebuilt from the pinned label archive, so edited or outdated files are found.
    """
    truth = json.loads((dataset / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    official = config["splits"][split]["official_split"]
    with zipfile.ZipFile(verify_archive(config["archives"]["labels"], root)) as bundle:
        images = [
            parse_label(
                json.loads(bundle.read(f"100k/{official}/{Path(row['file_name']).stem}.json")),
                official,
            )
            for row in truth["images"]
        ]
    digest = split_digest(images)
    if digest != json.loads(lock.read_text(encoding="utf-8"))[split]["sha256"]:
        raise RuntimeError(f"{split}: image list differs from {lock.name}")
    if truth != coco_ground_truth(images):
        raise RuntimeError(f"{split}: annotations differ from the source labels")
    manifest = (dataset / "manifests" / f"{split}.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in manifest.splitlines()]
    if [row["image_id"] for row in rows] != [image.image_id for image in images]:
        raise RuntimeError(f"{split}: manifest differs from the annotations")
    for row in rows:
        data = (dataset / "images" / split / f"{row['image_id']}.jpg").read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise RuntimeError(f"{split}: image {row['image_id']} has changed")
    return digest


def write_dataset(
    splits: dict[str, list[LabeledImage]], images_zip: Path, output: Path, config: dict[str, Any]
) -> None:
    """Write into a temporary folder, then rename, so a failed run never looks complete."""
    if output.exists():
        raise RuntimeError(f"{output.name}/ already exists; it was not changed")
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # only ever left behind by a failed run of this function
    for folder in ("images", "labels"):
        for split in splits:
            (partial / folder / split).mkdir(parents=True)
    (partial / "annotations").mkdir()
    (partial / "manifests").mkdir()

    with zipfile.ZipFile(images_zip) as bundle:
        members = {
            (parts[-2], parts[-1]): name
            for name in bundle.namelist()
            if name.endswith(".jpg") and len(parts := name.split("/")) >= 2
        }
        for split, images in splits.items():
            rows = []
            for image in images:
                data = bundle.read(members[(image.official_split, f"{image.image_id}.jpg")])
                path = partial / "images" / split / f"{image.image_id}.jpg"
                path.write_bytes(data)
                with Image.open(path) as decoded:
                    decoded.load()  # a full decode detects corrupt or truncated files
                    if decoded.size != (WIDTH, HEIGHT) or decoded.format != "JPEG":
                        raise RuntimeError(f"{image.image_id}: unexpected size or format")
                label = partial / "labels" / split / f"{image.image_id}.txt"
                lines = [to_yolo_line(item) + "\n" for item in image.boxes]
                label.write_text("".join(lines), encoding="utf-8", newline="\n")
                rows.append(
                    {
                        "image_id": image.image_id,
                        "relative_path": f"images/{split}/{image.image_id}.jpg",
                        "annotation_path": f"labels/{split}/{image.image_id}.txt",
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "source_dataset": config["source_dataset"],
                        "release": config["release"],
                        "source_license": config["source_license"],
                        "mapping_version": config["mapping_version"],
                        "official_split": image.official_split,
                        "split": split,
                        "scene_group": image.group,
                        "sequence_id": None,
                        "width": WIDTH,
                        "height": HEIGHT,
                        "time_of_day": image.time_of_day,
                        "weather": image.weather,
                        "scene_type": image.scene,
                        "boxes": len(image.boxes),
                        "removed_labels": dict(image.removed),
                    }
                )
            (partial / "manifests" / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
            )
            (partial / "annotations" / f"{split}.json").write_text(
                json.dumps(coco_ground_truth(images)), encoding="utf-8"
            )
    # The held-out split is left out on purpose, so training code cannot reach it by accident.
    dataset = {
        "path": output.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(PROJECT_CLASSES)),
    }
    (partial / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), "utf-8")
    partial.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-only", action="store_true")
    parser.add_argument(
        "--create-lock", action="store_true", help="freeze new splits; only for a new dataset"
    )
    args = parser.parse_args()
    config = load_config()
    splits = build_splits(config, REPO_ROOT)
    check_lock(splits, LOCK, create=args.create_lock)
    for name, images in splits.items():
        print(f"{name}: {len(images)} images, sha256 {split_digest(images)}")
    if not args.splits_only:
        archive = verify_archive(config["archives"]["images"], REPO_ROOT)
        write_dataset(splits, archive, REPO_ROOT / "data" / "processed" / "bdd100k", config)
        print("Wrote data/processed/bdd100k")


if __name__ == "__main__":
    main()
