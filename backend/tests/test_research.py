"""The research replay is read-only, limited to approved recordings, and apart from uploads."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import schemas
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.detector import Registry
from backend.app.services.research import approved
from ml.checkpoints import REPO_ROOT

URL = "/api/v1/research/scenarios"
ID = approved()[0]


def moment(frame: int) -> dict[str, Any]:
    return {"frame": frame, "seconds": frame / 5, "depth_m": 20.0, "closing_mps": 5.0}


def recording(**changes: Any) -> dict[str, Any]:
    """A made-up recording: one matched candidate, one false one and one missed event."""
    known = {"track_id": 1, "label": "car", "confidence": 0.9, "box": [0.1, 0.1, 0.2, 0.2]}
    objects = [
        {**known, "depth_m": 20.0, "reason": None},
        {**known, "track_id": 2, "depth_m": None, "reason": "methods_disagree"},
    ]
    span = {"start": moment(0), "end": moment(2), "frames": [0, 1, 2]}
    box = {"frame": 0, "box": [0.1, 0.1, 0.2, 0.2], "depth_m": 21.0}
    return {
        "scenario_id": ID,
        "split": "test",
        "provenance": {"detector": "fake", "depth_model": "fake", "path": "C:/private"},
        "width": 100,
        "height": 200,
        "prediction": {
            "frames": [{"seconds": i / 5, "objects": objects} for i in range(3)],
            "events": [
                {**span, "track": "1", "label": "truck"},
                {**span, "track": "2", "label": "car"},
            ],
        },
        "reference": {
            "events": [
                {**span, "track": "x", "group": "vehicle"},
                {**span, "track": "y", "group": "person"},
            ],
            "boxes": {"x": [box], "y": []},
        },
        "comparison": {"matched": [[0, 0]], "missed": {"1": "object not tracked"}},
        **changes,
    }


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        research_dir=tmp_path / "research", reports_dir=tmp_path, jobs_dir=tmp_path / "jobs"
    )
    # Reading recordings must work without any model, so none is given.
    return TestClient(create_app(settings, load=lambda _: Registry({})), "http://localhost")


def save(tmp_path: Path, content: dict[str, Any], folder: str = ID) -> None:
    target = tmp_path / "research" / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / "scenario.json").write_text(json.dumps(content), encoding="utf-8")
    (target / "0000.jpg").write_bytes(b"picture")


def test_predictions_and_reference_are_separate_and_labeled(
    client: TestClient, tmp_path: Path
) -> None:
    save(tmp_path, recording())
    reply = client.get(f"{URL}/{ID}")
    body = reply.json()
    assert reply.status_code == 200
    assert body["banner"] == "OFFLINE SIMULATION / NOT FOR DRIVING"
    assert {c["source_kind"] for c in body["candidates"]} == {"predicted_candidate"}
    assert {c["source_kind"] for c in body["references"]} == {"reference_event"}
    assert [c["matched_reference_id"] for c in body["candidates"]] == ["reference-1", None]
    assert [r["missed_reason"] for r in body["references"]] == [None, "object not tracked"]
    assert body["candidates"][0]["object_class"] == "car"  # as drawn during the event
    unavailable = body["frames"][0]["objects"][1]
    assert (unavailable["distance_m"], unavailable["unavailable_reason"]) == (
        None,
        "methods_disagree",
    )
    assert "private" not in reply.text
    catalog = client.get(URL).json()
    [summary] = catalog["scenarios"]
    assert (summary["candidates"], summary["references"], summary["matched"]) == (2, 2, 1)
    assert catalog["evaluation"] is None
    image = client.get(f"{URL}/{ID}/frames/0/image")
    assert (image.content, image.headers["content-type"]) == (b"picture", "image/jpeg")


def test_only_approved_scenarios_can_be_opened(client: TestClient, tmp_path: Path) -> None:
    save(tmp_path, recording(scenario_id="mine"), "mine")
    development = json.loads(
        (REPO_ROOT / "ml" / "configs" / "research_drives.json").read_text(encoding="utf-8")
    )["dev"][0]
    for name in ("mine", "..", "%2e%2e%2f..", development):
        for path in (f"{URL}/{name}", f"{URL}/{name}/frames/0/image"):
            assert client.get(path).status_code == 404
    assert client.get(URL).json()["scenarios"] == []
    assert client.get(f"{URL}/{ID}").json()["error"]["code"] == "no_recording"
    assert client.get(f"{URL}/{ID}/frames/7/image").json()["error"]["code"] == "unknown_frame"


@pytest.mark.parametrize(
    "change", [{"split": "dev"}, {"scenario_id": "other"}, {"prediction": {}}, {"width": "x"}]
)
def test_damaged_or_wrong_recordings_are_refused(
    client: TestClient, tmp_path: Path, change: dict[str, Any]
) -> None:
    save(tmp_path, recording(**change))
    reply = client.get(f"{URL}/{ID}")
    assert (reply.status_code, reply.json()["error"]["code"]) == (500, "invalid_recording")


def test_a_development_report_is_never_shown_as_the_test(
    client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "research_test.json").write_text('{"split": "dev"}', encoding="utf-8")
    assert client.get(URL).json()["error"]["code"] == "invalid_report"


def test_research_routes_only_read(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    research = {path: set(methods) for path, methods in paths.items() if "/research" in path}
    assert len(research) == 3
    assert all(methods == {"get"} for methods in research.values())
    for path in (URL, f"{URL}/{ID}", "/api/v1/research", "/api/v1/research/upload"):
        assert client.post(path, files={"video": b"clip"}).status_code in (404, 405)


def test_uploads_cannot_produce_events_or_distances() -> None:
    """The video report must not contain research types, and its code must not import them."""
    research = {
        *("EventCandidate", "ReferenceEvent", "ResearchObject", "ResearchFrame", "ResearchMoment"),
    }
    for model in (schemas.VideoExport, schemas.SceneReport, schemas.DetectionResponse):
        schema = json.dumps(model.model_json_schema())
        assert not [name for name in research if name in schema]
        assert not [w for w in ("distance_m", "closing", "proximity", "warning_") if w in schema]
    app = REPO_ROOT / "backend" / "app"
    for path in app.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for module in ("ml.events", "ml.research", "ml.spatial", "ml.depth", "evaluate_research"):
            assert f"import {module}" not in text and f"from {module}" not in text, path.name
        if path.name in ("videos.py", "jobs.py", "report.py", "scene_analytics.py"):
            assert not re.search(r"import .*research|from .*research", text), path.name
