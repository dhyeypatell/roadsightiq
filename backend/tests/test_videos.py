import io
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.services.detector import BASELINE, FINETUNED
from backend.tests.conftest import FakeDetector, clip
from backend.tests.test_api import assert_error

URL = "/api/v1/videos"


@pytest.fixture
def mp4(tmp_path: Path) -> bytes:
    return clip(tmp_path / "clip.mp4", seconds=2, fps=10).read_bytes()


def send(client: TestClient, data: bytes, model_id: str = BASELINE, fps: Any = 5) -> Any:
    return client.post(
        URL,
        files={"video": ("..\\evil/../a.mp4", data)},
        data={"model_id": model_id, "sample_fps": str(fps)},
    )


def wait(client: TestClient, job_id: str, *states: str) -> Any:
    deadline = time.monotonic() + 10
    while True:
        job = client.get(f"{URL}/{job_id}").json()
        if job["state"] in (states or ("completed", "failed", "canceled")):
            return job
        assert time.monotonic() < deadline, job
        time.sleep(0.02)


class Gate:
    """Holds the detector until the test opens it."""

    def __init__(self, detector: FakeDetector) -> None:
        self.entered = threading.Event()
        self.open = threading.Event()
        detector.before = self

    def __call__(self) -> None:
        self.entered.set()
        assert self.open.wait(10)


@pytest.fixture
def gate(detector: FakeDetector) -> Gate:
    return Gate(detector)


def folders(settings: Settings) -> list[Path]:
    return list(settings.jobs_dir.iterdir())


def test_clip_from_upload_to_export(client: TestClient, mp4: bytes, settings: Settings) -> None:
    response = send(client, mp4)
    assert response.status_code == 202
    created = response.json()
    assert created["state"] in ("queued", "running")
    assert created["expected_frames"] == 10
    base = f"{URL}/{created['job_id']}"

    job = wait(client, created["job_id"])
    assert job["state"] == "completed", job["error"]
    assert job["processed_frames"] == 10
    assert job["sample_fps_effective"] == 5
    assert job["failed_frames"] == 0
    assert job["warnings"] == []
    assert job["summary"] == {"unique_observed_track_ids": 1, "track_ids_by_class": {"car": 1}}
    assert job["tracker"]["name"] == "ByteTrack"
    assert job["expires_at"] is not None

    page = client.get(f"{base}/frames?offset=8&limit=5").json()
    assert page["total"] == 10
    assert [f["frame_index"] for f in page["frames"]] == [8, 9]
    assert [f["timestamp_ms"] for f in page["frames"]] == [1600, 1800]
    assert page["frames"][0]["predictions"][0]["track_id"] == 1

    # Each preview must be the frame that was analyzed: source frame 6 is gray level 30.
    picture = client.get(f"{base}/frames/3/image")
    assert picture.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(picture.content)) as image:
        assert image.size == (64, 48)
        assert image.convert("L").getpixel((30, 20)) == pytest.approx(30, abs=4)
        assert not image.getexif()

    export = client.get(f"{base}/export").json()
    assert export["job"] == job
    assert len(export["frames"]) == 10
    assert "evil" not in client.get(f"{base}/export").text

    [folder] = folders(settings)
    assert not (folder / "input.mp4").exists()  # the upload is deleted after processing
    assert client.delete(base).status_code == 204
    assert folders(settings) == []
    assert_error(client.get(base), 404, "unknown_job")


def test_invalid_requests(client: TestClient, mp4: bytes, settings: Settings) -> None:
    assert_error(send(client, b"no video"), 415, "unsupported_video")
    assert_error(send(client, b""), 400, "empty_file")
    assert_error(send(client, mp4, "nope"), 404, "unknown_model")
    assert_error(send(client, mp4, FINETUNED), 503, "model_unavailable")
    for fps in (0, 5.1, "nan", "inf"):
        assert_error(send(client, mp4, fps=fps), 422, "invalid_request")
    assert_error(client.get(f"{URL}/..%2f..%2fsecret"), 404, "not_found")
    assert folders(settings) == []


def test_video_limit_does_not_apply_to_images(client: TestClient, app: FastAPI) -> None:
    app.state.settings.max_video_bytes = 300_000
    assert_error(send(client, b"x" * 300_001), 413, "too_large")
    response = client.post(
        "/api/v1/detections", files={"image": b"x" * 300_000}, data={"model_id": BASELINE}
    )
    assert_error(response, 413, "too_large")


def test_results_are_available_only_when_complete(
    client: TestClient, mp4: bytes, gate: Gate
) -> None:
    base = f"{URL}/{send(client, mp4).json()['job_id']}"
    assert gate.entered.wait(5)
    for path in ("/frames", "/frames/0/image", "/export"):
        assert_error(client.get(base + path), 409, "not_completed")
    assert_error(client.delete(base), 409, "still_active")
    gate.open.set()


def test_cancel_while_running(
    client: TestClient, mp4: bytes, gate: Gate, settings: Settings
) -> None:
    job_id = send(client, mp4).json()["job_id"]
    assert gate.entered.wait(5)
    assert client.post(f"{URL}/{job_id}/cancel").json()["state"] == "canceling"
    gate.open.set()
    job = wait(client, job_id)
    assert job["state"] == "canceled"
    assert job["processed_frames"] < 10
    assert job["summary"] is None
    assert_error(client.get(f"{URL}/{job_id}/export"), 409, "not_completed")
    assert_error(client.post(f"{URL}/{job_id}/cancel"), 409, "already_finished")
    deadline = time.monotonic() + 5
    while folders(settings):  # removed just after the state changes
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_queue_is_bounded_and_queued_jobs_can_be_canceled(
    client: TestClient, mp4: bytes, gate: Gate
) -> None:
    first, second, third = (send(client, mp4).json()["job_id"] for _ in range(3))
    refused = send(client, mp4)
    assert_error(refused, 503, "busy")
    assert refused.headers["Retry-After"] == "10"
    assert client.post(f"{URL}/{second}/cancel").json()["state"] == "canceled"
    gate.open.set()
    assert [wait(client, j)["state"] for j in (first, second, third)] == [
        "completed",
        "canceled",
        "completed",
    ]


def test_photos_are_still_answered_during_a_video(
    client: TestClient, mp4: bytes, detector: FakeDetector
) -> None:
    from backend.tests.conftest import picture

    detector.before = lambda: time.sleep(0.05)
    job_id = send(client, mp4).json()["job_id"]
    wait(client, job_id, "running")
    response = client.post(
        "/api/v1/detections", files={"image": picture()}, data={"model_id": BASELINE}
    )
    assert response.status_code == 200
    assert client.get(f"{URL}/{job_id}").json()["state"] == "running"
    assert wait(client, job_id)["state"] == "completed"


@pytest.mark.parametrize("timeout", [False, True])
def test_failure_is_reported_without_partial_results(
    client: TestClient, mp4: bytes, detector: FakeDetector, settings: Settings, timeout: bool
) -> None:
    def fail() -> None:
        raise RuntimeError("C:/private/path")

    slow: Callable[[], object] = lambda: time.sleep(0.05)  # noqa: E731
    detector.before = slow if timeout else fail
    if timeout:
        settings.video_timeout_seconds = 0.12
    response = send(client, mp4)
    job = wait(client, response.json()["job_id"])
    assert job["state"] == "failed"
    assert job["error"]["code"] == ("timeout" if timeout else "internal_error")
    assert "private" not in str(job)
    assert job["summary"] is None


def test_expired_and_full_storage(
    client: TestClient, app: FastAPI, mp4: bytes, settings: Settings
) -> None:
    settings.max_stored_videos = 1
    job_id = send(client, mp4).json()["job_id"]
    wait(client, job_id)
    assert_error(send(client, mp4), 503, "storage_full")
    app.state.jobs._jobs[job_id].expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert_error(client.get(f"{URL}/{job_id}"), 404, "unknown_job")
    assert folders(settings) == []
    assert send(client, mp4).status_code == 202


def test_leftovers_of_a_crash_are_removed(app: FastAPI, settings: Settings) -> None:
    import os

    old, recent, other = (settings.jobs_dir / n for n in ("a" * 32, "b" * 32, "keep-me"))
    for folder in (old, recent, other):
        folder.mkdir(parents=True)
    for folder in (old, other):
        os.utime(folder, (0, 0))
    with TestClient(app, base_url="http://localhost"):
        deadline = time.monotonic() + 5
        while old.exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
    assert recent.exists()  # it may belong to another running server
    assert other.exists()
