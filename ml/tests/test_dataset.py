"""Dataset pipeline tests on tiny generated labels and images (no BDD100K data)."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from ml.audit_dataset import audit
from ml.bdd import LabeledImage, parse_label, to_yolo_line
from ml.prepare_dataset import (
    LOCK,
    check_lock,
    coco_ground_truth,
    load_config,
    verify_archive,
    verify_prepared_split,
    write_dataset,
)
from ml.splits import SplitRequest, select_splits, split_digest
from ml.taxonomy import UnknownCategoryError

CATEGORIES = ("car", "truck", "bus", "person", "bike", "motor", "traffic light")


def box(category: str, x1: float, y1: float, x2: float, y2: float) -> dict[str, Any]:
    return {
        "category": category,
        "attributes": {"occluded": True, "truncated": False},
        "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def document(image_id: str, *objects: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": image_id,
        "attributes": {"weather": "undefined", "scene": "highway", "timeofday": "night"},
        "frames": [{"objects": list(objects)}],
    }


def make_documents() -> list[tuple[str, dict[str, Any]]]:
    """120 labels, two per group; every class appears regularly."""
    return [
        (
            "val" if i % 4 < 2 else "train",
            document(f"{i // 2:08x}-{i:08x}", box(CATEGORIES[i % 7], 10, 20, 110, 220)),
        )
        for i in range(120)
    ]


def make_pool() -> list[LabeledImage]:
    return [parse_label(label, split) for split, label in make_documents()]


REQUESTS = {
    "holdout": SplitRequest("val", 10, 1),
    "val": SplitRequest("train", 10, 1),
    "train": SplitRequest("train", 14, 2),
}


def test_parse_maps_clips_and_counts_removed_labels() -> None:
    car = box("car", -5, 10, 1300, 730)
    image = parse_label(
        document(
            "0000000a-0000000b",
            car,
            car,
            box("rider", 1, 1, 5, 5),
            box("train", 1, 1, 5, 5),
            box("bus", 3, 7, 9, 7),
            {"category": "lane/crosswalk", "poly2d": []},
        ),
        "train",
    )
    assert [(b.class_id, b.box) for b in image.boxes] == [
        (0, (0, 10, 1280, 720)),
        (3, (1, 1, 5, 5)),
    ]
    assert image.removed == {"exact_duplicate": 1, "excluded_category": 1, "zero_area": 1}
    assert image.weather is None and image.time_of_day == "night"


def test_unknown_category_and_unsafe_id_are_rejected() -> None:
    with pytest.raises(UnknownCategoryError):
        parse_label(document("0000000a-0000000b", box("tram", 1, 1, 5, 5)), "train")
    with pytest.raises(ValueError, match="image ID"):
        parse_label(document("../../evil"), "train")


def test_yolo_line_is_hand_calculated() -> None:
    image = parse_label(document("0000000a-0000000b", box("bus", 320, 180, 960, 540)), "val")
    assert to_yolo_line(image.boxes[0]) == "2 0.500000 0.500000 0.500000 0.500000"


def test_splits_are_reproducible_disjoint_and_cover_classes() -> None:
    splits = select_splits(make_pool(), REQUESTS, seed=1)
    again = select_splits(reversed(make_pool()), REQUESTS, seed=1)
    assert splits == again
    assert select_splits(make_pool(), REQUESTS, seed=2) != splits
    groups = [image.group for images in splits.values() for image in images]
    assert len(groups) == len(set(groups)) == 34
    for name, request in REQUESTS.items():
        assert {image.official_split for image in splits[name]} == {request.official_split}
        for class_id in range(7):
            hits = sum(any(b.class_id == class_id for b in image.boxes) for image in splits[name])
            assert hits >= request.min_images_per_class


def test_impossible_class_minimum_is_an_error() -> None:
    with pytest.raises(ValueError, match="too few images"):
        select_splits(make_pool(), {"train": SplitRequest("train", 14, 50)}, seed=1)


def test_lock_accepts_identical_splits_and_rejects_changes(tmp_path: Path) -> None:
    lock = tmp_path / "lock.json"
    splits = select_splits(make_pool(), REQUESTS, seed=1)
    with pytest.raises(RuntimeError, match="missing"):
        check_lock(splits, lock)
    assert not lock.exists()
    check_lock(splits, lock, create=True)
    before = lock.read_bytes()
    check_lock(splits, lock)
    for create in (False, True):
        with pytest.raises(RuntimeError, match="frozen"):
            check_lock(select_splits(make_pool(), REQUESTS, seed=2), lock, create)
    assert lock.read_bytes() == before


def test_committed_lock_matches_configured_sizes() -> None:
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    wanted = {name: values["images"] for name, values in load_config()["splits"].items()}
    assert {name: values["images"] for name, values in locked.items()} == wanted


def test_archive_with_wrong_hash_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.zip").write_bytes(b"abc")
    with pytest.raises(RuntimeError, match="mismatch"):
        verify_archive({"path": "a.zip", "size_bytes": 3, "sha256": "0" * 64}, tmp_path)
    with pytest.raises(RuntimeError, match="incomplete"):
        verify_archive({"path": "a.zip", "size_bytes": 4, "sha256": "0" * 64}, tmp_path)


def prepare(tmp_path: Path) -> tuple[Path, Path, dict[str, list[LabeledImage]]]:
    pool = make_pool()
    splits = select_splits(pool, REQUESTS, seed=1)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for index, image in enumerate(pool):
            buffer = io.BytesIO()
            Image.new("RGB", (1280, 720), (index, 90, 90)).save(buffer, "JPEG")
            name = f"100k/{image.official_split}/{image.image_id}.jpg"
            bundle.writestr(name, buffer.getvalue())
    output = tmp_path / "out"
    write_dataset(splits, archive, output, load_config())
    return output, archive, splits


def test_write_then_audit(tmp_path: Path) -> None:
    output, archive, splits = prepare(tmp_path)

    dataset = yaml.safe_load((output / "dataset.yaml").read_text(encoding="utf-8"))
    assert "holdout" not in json.dumps(dataset)
    assert dataset["names"][6] == "traffic_light"
    result = audit(output)
    assert result["problems"] == []
    assert result["exact_duplicates_across_splits"] == result["groups_across_splits"] == 0
    assert result["splits"]["train"]["images"] == 14
    # Blank images all look alike, so the near-duplicate check must notice them.
    assert result["possible_near_duplicates_across_splits"]

    label = next((output / "labels" / "train").iterdir())
    label.write_text("9 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert any("invalid line" in problem for problem in audit(output)["problems"])
    with pytest.raises(RuntimeError, match="already exists"):
        write_dataset(splits, archive, output, load_config())


def test_audit_finds_files_that_are_not_in_the_manifest(tmp_path: Path) -> None:
    output, _, splits = prepare(tmp_path)
    leaked = splits["holdout"][0].image_id
    shutil.copy(output / f"images/holdout/{leaked}.jpg", output / f"images/train/{leaked}.jpg")
    missing = splits["val"][0].image_id
    (output / f"labels/val/{missing}.txt").unlink()
    assert audit(output)["problems"] == [
        f"images/train/{leaked}.jpg: not in the train manifest",
        f"labels/val/{missing}.txt: missing file",
    ]


def test_prepared_split_is_checked_against_lock_labels_and_images(tmp_path: Path) -> None:
    output, _, splits = prepare(tmp_path)
    labels = tmp_path / "labels.zip"
    with zipfile.ZipFile(labels, "w") as bundle:
        for official, label in make_documents():
            bundle.writestr(f"100k/{official}/{label['name']}.json", json.dumps(label))
    entry = {
        "path": labels.name,
        "size_bytes": labels.stat().st_size,
        "sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
    }
    config = {"archives": {"labels": entry}, "splits": {"val": {"official_split": "train"}}}
    lock = tmp_path / "lock.json"
    check_lock(splits, lock, create=True)

    def verify() -> str:
        return verify_prepared_split(output, "val", config, tmp_path, lock)

    assert verify() == split_digest(splits["val"])

    image = output / f"images/val/{splits['val'][0].image_id}.jpg"
    original = image.read_bytes()
    image.write_bytes(original + b"x")
    with pytest.raises(RuntimeError, match="has changed"):
        verify()
    image.write_bytes(original)

    annotations = output / "annotations" / "val.json"
    truth = json.loads(annotations.read_text(encoding="utf-8"))
    truth["annotations"][0]["bbox"][0] += 1
    annotations.write_text(json.dumps(truth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="annotations differ"):
        verify()
    truth["images"].pop()
    annotations.write_text(json.dumps(truth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="image list differs"):
        verify()


def test_coco_ground_truth_and_digest_follow_labels() -> None:
    images = make_pool()[:3]
    truth = coco_ground_truth(images)
    assert truth["annotations"][0]["bbox"] == [10, 20, 100, 200]
    assert [a["id"] for a in truth["annotations"]] == [1, 2, 3]
    assert split_digest(images) != split_digest(images[:2])
