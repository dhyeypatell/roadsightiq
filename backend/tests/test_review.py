from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.services.detector import FINETUNED, ModelEntry
from backend.tests.conftest import FakeDetector, clip
from backend.tests.test_api import assert_error
from backend.tests.test_videos import URL, Gate, send, wait
from ml.inference import Detection


@pytest.fixture
def base(client: TestClient, detector: FakeDetector, tmp_path: Path) -> str:
    """A finished clip in which one weak car is reported in every frame."""
    detector.result = [Detection(0, "car", 0.3, (0.1, 0.2, 0.5, 0.8))]
    job = send(client, clip(tmp_path / "c.mp4").read_bytes()).json()
    wait(client, job["job_id"])
    return f"{URL}/{job['job_id']}"


def candidate(client: TestClient, base: str) -> Any:
    (found,) = client.get(f"{base}/analysis").json()["review_candidates"]
    return found


def test_review_is_stored_apart_from_the_predictions(client: TestClient, base: str) -> None:
    before = client.get(f"{base}/analysis").json()
    frames = client.get(f"{base}/frames").json()
    name = candidate(client, base)["candidate_id"]
    assert before["reviews"][0]["status"] == "unreviewed"

    update = {"status": "manually_rejected", "note": "  a reflection "}
    response = client.patch(f"{base}/review/{name}", json=update)
    assert response.status_code == 200
    assert response.json()["note"] == "a reflection"
    assert response.json()["reviewed_at"] is not None

    after = client.get(f"{base}/analysis").json()
    assert after["reviews"][0]["status"] == "manually_rejected"
    assert {**after, "reviews": 0} == {**before, "reviews": 0}
    assert client.get(f"{base}/frames").json() == frames

    export = client.get(f"{base}/review/export").json()
    (record,) = export["records"]
    assert record["review"]["status"] == "manually_rejected"
    assert record["candidate"] == before["review_candidates"][0]
    assert export["job"]["model_version"]
    assert export["settings"] == before["settings"]


def test_invalid_reviews(client: TestClient, base: str) -> None:
    name = candidate(client, base)["candidate_id"]
    assert client.patch(f"{base}/review/{name}", json={"status": "ground_truth"}).status_code == 422
    long = {"status": "uncertain", "note": "x" * 501}
    assert client.patch(f"{base}/review/{name}", json=long).status_code == 422
    missing = client.patch(f"{base}/review/nope", json={"status": "uncertain"})
    assert_error(missing, 404, "unknown_candidate")
    assert_error(client.get(f"{URL}/nope/analysis"), 404, "unknown_job")


def test_no_report_before_the_clip_is_finished(
    client: TestClient, detector: FakeDetector, tmp_path: Path
) -> None:
    gate = Gate(detector)
    job = send(client, clip(tmp_path / "c.mp4").read_bytes()).json()
    assert_error(client.get(f"{URL}/{job['job_id']}/analysis"), 409, "not_completed")
    gate.open.set()


def upload(client: TestClient, path: Path) -> Any:
    files = {"video": clip(path).read_bytes()}
    return client.post(URL, files=files, data={"model_id": "baseline", "compare": "true"})


def test_comparison_needs_both_models(client: TestClient, tmp_path: Path) -> None:
    assert_error(upload(client, tmp_path / "c.mp4"), 503, "model_unavailable")


def test_second_model_sees_the_same_frames(
    app: FastAPI, client: TestClient, detector: FakeDetector, tmp_path: Path
) -> None:
    second = FakeDetector()
    second.result = [Detection(3, "person", 0.9, (0.6, 0.2, 0.8, 0.8))]
    app.state.registry.models[FINETUNED] = ModelEntry("fake-2", second)
    job = upload(client, tmp_path / "c.mp4").json()
    assert job["comparison_model_id"] == FINETUNED
    wait(client, job["job_id"])
    assert len(second.seen) == 10
    assert all((a == b).all() for a, b in zip(detector.seen, second.seen, strict=True))
    frame = client.get(f"{URL}/{job['job_id']}/frames").json()["frames"][0]
    assert [p["label"] for p in frame["predictions"]] == ["car"]
    assert [p["label"] for p in frame["comparison"]] == ["person"]
    found = client.get(f"{URL}/{job['job_id']}/analysis").json()["review_candidates"]
    assert {c["predictions"][0]["model_id"] for c in found} == {"baseline", FINETUNED}
