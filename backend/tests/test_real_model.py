"""The API with the real pinned baseline on the CPU. Skips where the model or ml group is absent."""

import time
from collections.abc import Iterator
from importlib.util import find_spec
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.tests.conftest import isolated_settings, picture
from ml.checkpoints import load_spec
from ml.geometry import iou
from ml.inference import detect, load_model
from scripts.make_clip import write_clip
from scripts.smoke_inference import sample_photo

SPEC = load_spec()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("ultralytics") is None, reason="ml group not installed"),
    pytest.mark.skipif(not SPEC.path.exists(), reason="run scripts.fetch_model first"),
]


@pytest.fixture(scope="module")
def real_client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = isolated_settings(
        device="cpu",
        finetuned_run="does-not-exist",
        baseline_image_size=640,
        jobs_dir=tmp_path_factory.mktemp("jobs"),
    )
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        yield client


def test_api_matches_the_evaluated_pipeline(real_client: TestClient) -> None:
    """Uploads are decoded by Pillow, evaluation files by OpenCV. Both must agree closely."""
    response = real_client.post(
        "/api/v1/detections",
        files={"image": sample_photo().read_bytes()},
        data={"model_id": "baseline"},
    )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    expected = [
        d for d in detect(load_model(SPEC), sample_photo(), SPEC, "cpu") if d.confidence >= 0.5
    ]
    assert {d.label for d in expected} >= {"bus", "person"}
    for d in expected:
        assert any(
            p["class_id"] == d.class_id
            and p["confidence"] == pytest.approx(d.confidence, abs=0.02)
            and iou(tuple(p["box"].values()), d.box) > 0.95
            for p in predictions
        )


def test_bad_upload_is_explained_with_ultralytics_loaded(real_client: TestClient) -> None:
    response = real_client.post(
        "/api/v1/detections", files={"image": b"not an image"}, data={"model_id": "baseline"}
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_image"


def test_missing_run_is_reported(real_client: TestClient) -> None:
    assert real_client.get("/ready").json()["models"] == {"baseline": True, "finetuned": False}


@pytest.mark.parametrize("size", [(16, 16), (16, 10_000), (10_000, 16)])
def test_extreme_shapes_do_not_crash(real_client: TestClient, size: tuple[int, int]) -> None:
    response = real_client.post(
        "/api/v1/detections", files={"image": picture("PNG", size)}, data={"model_id": "baseline"}
    )
    assert response.status_code == 200


def test_clip_keeps_one_id_on_the_bus(real_client: TestClient, tmp_path: Path) -> None:
    """Real decoder, detector and tracker on a photo that slides sideways."""
    path = tmp_path / "clip.mp4"
    write_clip(sample_photo(), path)
    created = real_client.post(
        "/api/v1/videos",
        files={"video": path.read_bytes()},
        data={"model_id": "baseline", "sample_fps": "5"},
    )
    assert created.status_code == 202
    url = f"/api/v1/videos/{created.json()['job_id']}"
    deadline = time.monotonic() + 60
    while (job := real_client.get(url).json())["state"] in ("queued", "running"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert job["state"] == "completed"
    frames = real_client.get(f"{url}/export").json()["frames"]
    assert len(frames) == 15
    buses = [{p["track_id"] for p in f["predictions"] if p["label"] == "bus"} for f in frames]
    ids = set.union(*buses) - {None}
    assert len(ids) == 1
    assert sum(ids <= seen for seen in buses) >= 13
