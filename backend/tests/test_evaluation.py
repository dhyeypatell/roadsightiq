"""The numbers here are made up to test the route. They are not results."""

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.app.config import Settings

URL = "/api/v1/evaluation"


def report(model_id: str, **changes: Any) -> dict[str, Any]:
    score = {"images": 2, "map_50_95": 0.5, "map_50": 0.6}
    return {
        "model_id": model_id,
        "model_version": "fake",
        "checkpoint_sha256": "a",
        "split": "holdout",
        "split_sha256": "b",
        "ground_truth_sha256": "c",
        "date": "2026-01-01",
        "code_revision": "d",
        "hardware": "fake",
        "private_path": "C:/private",
        "settings": {
            "image_size": 960,
            "ap_confidence_floor": 0.001,
            "ap_max_detections_per_image": 100,
            "operating_confidence": 0.25,
            "operating_iou": 0.5,
        },
        "average_precision": {
            **score,
            "per_class": {"car": {"ap_50_95": None, "ap_50": None, "boxes": 0}},
        },
        "operating_point": {"all": {"precision": None, "recall": 0.5, "tp": 1, "fp": 0, "fn": 1}},
        "conditions": {
            "weather": {"foggy": {"images": 1, "map_50_95": None, "note": "too few images"}}
        },
        **changes,
    }


def save(folder: Path, name: str, content: Any) -> None:
    (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")


def test_missing_report_is_404(client: TestClient, settings: Settings) -> None:
    save(settings.reports_dir, settings.baseline_report, report("baseline"))
    response = client.get(URL)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "no_evaluation"


def test_saved_reports_are_returned_unchanged(client: TestClient, settings: Settings) -> None:
    save(settings.reports_dir, settings.baseline_report, report("baseline"))
    save(settings.reports_dir, settings.finetuned_report, report("finetuned"))
    response = client.get(URL)
    assert response.status_code == 200
    body = response.json()
    assert body["finetuned"]["average_precision"] == report("x")["average_precision"]
    assert body["finetuned"]["conditions"]["weather"]["foggy"]["note"] == "too few images"
    # What was not measured is absent, not zero.
    assert body["difference"] is None
    assert body["speed"] == []
    assert body["tracking"] is None
    assert "private" not in response.text


def test_tracking_report_must_be_for_the_same_model(client: TestClient, settings: Settings) -> None:
    scores = {
        "idf1": 0.5,
        "id_switches": 3,
        "detection_recall": 0.5,
        "detection_precision": None,
        "true_boxes": 9,
        "true_objects": 2,
    }
    result = {"all": scores, "groups": {"vehicle": scores}, "settings": {}}
    tracking = {
        "split": "tracking_test",
        "checkpoint_sha256": "a",
        "date": "2026-01-01",
        "frames": 5,
        "drives": 2,
        "chosen": result,
        "defaults": result,
        "interval_95": {"idf1": [0.4, 0.6], "idf1_gain": [0.0, 0.1]},
    }
    save(settings.reports_dir, settings.baseline_report, report("baseline"))
    save(settings.reports_dir, settings.finetuned_report, report("finetuned"))
    save(settings.reports_dir, settings.tracking_report, tracking)
    assert client.get(URL).json()["tracking"]["chosen"]["all"] == scores
    save(settings.reports_dir, settings.tracking_report, {**tracking, "checkpoint_sha256": "z"})
    assert client.get(URL).status_code == 500


def test_reports_that_cannot_be_compared(client: TestClient, settings: Settings) -> None:
    save(settings.reports_dir, settings.baseline_report, report("baseline"))
    changed = report("finetuned", ground_truth_sha256="other")
    save(settings.reports_dir, settings.finetuned_report, changed)
    assert client.get(URL).json()["error"]["code"] == "invalid_report"


def test_difference_must_be_for_these_reports(client: TestClient, settings: Settings) -> None:
    save(settings.reports_dir, settings.baseline_report, report("baseline"))
    save(settings.reports_dir, settings.finetuned_report, report("finetuned"))
    content = {"first": "a", "second": "b", "difference": 0.1, "interval_95": [0, 1]}
    save(settings.reports_dir, settings.difference_report, {**content, "resamples": 10})
    assert client.get(URL).json()["error"]["code"] == "invalid_report"


def test_damaged_report(client: TestClient, settings: Settings) -> None:
    path = settings.reports_dir / f"{settings.baseline_report}.json"
    path.write_text("{", encoding="utf-8")
    response = client.get(URL)
    assert response.status_code == 500
    assert str(settings.reports_dir) not in response.text
