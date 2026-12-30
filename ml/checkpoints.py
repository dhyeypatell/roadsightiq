"""Pinned checkpoint metadata, download and integrity checks.

A .pt file is a Python pickle, so loading one can execute code. Every checkpoint is
therefore checked against a pinned size and SHA-256 before anything loads it.
"""

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG = REPO_ROOT / "ml" / "configs" / "baseline.yaml"


class CheckpointError(RuntimeError):
    """The checkpoint is missing or is not the pinned file."""


@dataclass(frozen=True)
class PinnedFile:
    model_version: str
    license: str
    source_url: str
    size_bytes: int
    sha256: str
    path: Path


@dataclass(frozen=True)
class CheckpointSpec(PinnedFile):
    image_size: int
    candidate_threshold: float
    max_detections: int


def load_spec(config: Path = BASELINE_CONFIG, root: Path = REPO_ROOT) -> CheckpointSpec:
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    inference = raw["inference"]
    return CheckpointSpec(
        model_version=raw["model_version"],
        license=raw["license"],
        source_url=raw["source_url"],
        size_bytes=raw["size_bytes"],
        sha256=raw["sha256"],
        path=root / raw["local_path"],
        image_size=inference["image_size"],
        candidate_threshold=inference["candidate_threshold"],
        max_detections=inference["max_detections"],
    )


def load_run_spec(run: str, root: Path = REPO_ROOT) -> CheckpointSpec:
    """Describe a fine-tuned checkpoint, using the size and hash recorded when it was trained."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run):
        raise ValueError(f"Invalid run name: {run!r}")
    folder = root / "artifacts" / "finetuned" / run
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    return replace(
        load_spec(root=root),
        model_version=run,
        source_url="",  # local only: never downloaded
        size_bytes=record["best_checkpoint"]["size_bytes"],
        sha256=record["best_checkpoint"]["sha256"],
        path=folder / "weights" / "best.pt",
        image_size=record["settings"]["imgsz"],
    )


def verify(spec: PinnedFile, path: Path | None = None) -> Path:
    """Return the path if the file matches the pin; otherwise raise CheckpointError."""
    path = path or spec.path
    if not path.is_file():
        raise CheckpointError(f"{path.name} not found. Run: uv run python -m scripts.fetch_model")
    size = path.stat().st_size
    if size != spec.size_bytes:
        raise CheckpointError(f"{path.name}: expected {spec.size_bytes} bytes, found {size}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != spec.sha256:
        raise CheckpointError(f"{path.name}: SHA-256 mismatch, found {digest}")
    return path


def fetch(spec: PinnedFile) -> Path:
    """Download the checkpoint if absent. An existing file is verified, never overwritten."""
    if spec.path.exists():
        return verify(spec)
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    partial = spec.path.with_name(spec.path.name + ".part")
    try:
        with (
            urllib.request.urlopen(spec.source_url, timeout=60) as response,
            partial.open("wb") as out,
        ):
            # Read at most one byte past the pin, so a wrong file cannot fill the disk.
            remaining = spec.size_bytes + 1
            while remaining > 0 and (chunk := response.read(min(1 << 20, remaining))):
                out.write(chunk)
                remaining -= len(chunk)
        verify(spec, partial)
        partial.replace(spec.path)
    finally:
        partial.unlink(missing_ok=True)
    return spec.path
