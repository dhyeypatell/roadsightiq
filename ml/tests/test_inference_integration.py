"""Real inference with the pinned checkpoint. Skips where the model or ml group is absent."""

from importlib.util import find_spec
from typing import Any

import pytest

from ml.checkpoints import load_spec
from ml.geometry import iou
from ml.inference import Detection, detect, load_model, resolve_device
from scripts.make_fixture import FIXTURE
from scripts.smoke_inference import sample_photo

SPEC = load_spec()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("ultralytics") is None, reason="ml group not installed"),
    pytest.mark.skipif(not SPEC.path.exists(), reason="run scripts.fetch_model first"),
]


@pytest.fixture(scope="module")
def model() -> Any:
    return load_model(SPEC)


@pytest.fixture(scope="module")
def cpu_detections(model: Any) -> list[Detection]:
    return detect(model, sample_photo(), SPEC, "cpu")


def test_checkpoint_declares_the_reviewed_license(model: Any) -> None:
    assert SPEC.license in model.ckpt["license"]


def test_analytics_are_disabled(model: Any) -> None:
    from ultralytics.utils.events import events

    assert events.enabled is False


def test_finds_the_bus_and_people_in_a_real_photo(cpu_detections: list[Detection]) -> None:
    confident = {d.label for d in cpu_detections if d.confidence >= 0.5}
    assert {"bus", "person"} <= confident


def test_detections_follow_the_contract(cpu_detections: list[Detection]) -> None:
    for d in cpu_detections:
        assert SPEC.candidate_threshold <= d.confidence <= 1
        assert 0 <= d.box[0] < d.box[2] <= 1
        assert 0 <= d.box[1] < d.box[3] <= 1


def test_drawing_runs_without_error(model: Any) -> None:
    # A drawing has no correct answer for the model, so only successful execution is checked.
    assert isinstance(detect(model, FIXTURE, SPEC, "cpu"), list)


def test_device_names_resolve_to_the_real_hardware() -> None:
    import torch

    assert resolve_device("cpu")[0] == "cpu"
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_device("mps")
    if torch.cuda.is_available():
        expected = ("cuda:0", torch.cuda.get_device_name(0))
        assert resolve_device("0") == resolve_device("cuda") == resolve_device("cuda:0") == expected


def test_gpu_agrees_with_cpu(model: Any, cpu_detections: list[Detection]) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    gpu = detect(model, sample_photo(), SPEC, "cuda:0")
    for expected in (d for d in cpu_detections if d.confidence >= 0.5):
        assert any(
            d.class_id == expected.class_id
            and iou(d.box, expected.box) > 0.95
            and d.confidence == pytest.approx(expected.confidence, abs=0.02)
            for d in gpu
        )
