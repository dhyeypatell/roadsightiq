import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ml.checkpoints import (
    BASELINE_CONFIG,
    REPO_ROOT,
    CheckpointError,
    CheckpointSpec,
    fetch,
    load_run_spec,
    load_spec,
    verify,
)

CONTENT = b"stand-in checkpoint bytes"


@pytest.fixture
def spec(tmp_path: Path) -> CheckpointSpec:
    source = tmp_path / "source.bin"
    source.write_bytes(CONTENT)
    return replace(
        load_spec(),
        source_url=source.as_uri(),
        size_bytes=len(CONTENT),
        sha256=hashlib.sha256(CONTENT).hexdigest(),
        path=tmp_path / "out" / "model.pt",
    )


def test_fetch_downloads_and_verifies(spec: CheckpointSpec) -> None:
    assert fetch(spec).read_bytes() == CONTENT


@pytest.mark.parametrize("change", [{"sha256": "0" * 64}, {"size_bytes": 3}])
def test_failed_verification_leaves_no_file(
    spec: CheckpointSpec, change: dict[str, str | int]
) -> None:
    with pytest.raises(CheckpointError):
        fetch(replace(spec, **change))  # type: ignore[arg-type]
    assert list(spec.path.parent.iterdir()) == []


def test_existing_wrong_file_is_rejected_but_not_overwritten(spec: CheckpointSpec) -> None:
    spec.path.parent.mkdir()
    spec.path.write_bytes(b"x" * len(CONTENT))
    with pytest.raises(CheckpointError, match="mismatch"):
        fetch(spec)
    assert spec.path.read_bytes() == b"x" * len(CONTENT)


def test_missing_file_message_says_how_to_fix_it(spec: CheckpointSpec) -> None:
    with pytest.raises(CheckpointError, match=r"scripts\.fetch_model"):
        verify(spec)


def test_run_checkpoint_must_match_the_hash_recorded_at_training(tmp_path: Path) -> None:
    config = tmp_path / BASELINE_CONFIG.relative_to(REPO_ROOT)
    config.parent.mkdir(parents=True)
    config.write_bytes(BASELINE_CONFIG.read_bytes())
    weights = tmp_path / "artifacts" / "finetuned" / "run-1" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(CONTENT)
    best = {"size_bytes": len(CONTENT), "sha256": hashlib.sha256(CONTENT).hexdigest()}
    record = {"best_checkpoint": best, "settings": {"imgsz": 960}}
    (weights.parents[1] / "run.json").write_text(json.dumps(record), encoding="utf-8")

    spec = load_run_spec("run-1", tmp_path)
    assert spec.image_size == 960
    assert verify(spec) == weights
    weights.write_bytes(b"x" * len(CONTENT))
    with pytest.raises(CheckpointError, match="mismatch"):
        verify(spec)
    with pytest.raises(ValueError, match="Invalid run name"):
        load_run_spec("../elsewhere", tmp_path)
