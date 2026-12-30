"""Checks that weights, datasets and secrets cannot be committed by accident."""

import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from ml.checkpoints import REPO_ROOT, load_spec
from scripts.make_fixture import FIXTURE, draw_scene


def is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path], cwd=REPO_ROOT, check=False
    )
    assert result.returncode in (0, 1), "git check-ignore failed"
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        load_spec().path.relative_to(REPO_ROOT).as_posix(),
        "yolo26n.pt",
        "ml/nested/best.onnx",
        "data/raw/bdd100k/images/a.jpg",
        "data/manifests/train.json",
        "bdd100k_images_100k.zip",
        "clip.mp4",
        ".env",
    ],
)
def test_private_artifacts_are_ignored(path: str) -> None:
    assert is_ignored(path)


@pytest.mark.parametrize("path", ["README.md", ".env.example", "uv.lock", "ml/geometry.py"])
def test_project_files_are_not_ignored(path: str) -> None:
    assert not is_ignored(path)


def test_no_weights_or_datasets_are_tracked() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    weights = {".pt", ".pth", ".onnx", ".safetensors", ".ckpt", ".zip", ".tar", ".mp4"}
    assert [
        p for p in tracked if Path(p).suffix in weights or p.startswith(("data/", "artifacts/"))
    ] == []


def test_fixture_matches_its_generator() -> None:
    with Image.open(FIXTURE) as image:
        assert image.size == (320, 180)
        assert ImageChops.difference(image.convert("RGB"), draw_scene()).getbbox() is None
