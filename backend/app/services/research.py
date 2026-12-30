"""Read the recordings that ml.evaluate_research prepared. Nothing is predicted here.

Only drives on the committed list of approved test drives can be opened. No model is loaded and no
upload reaches this module, so an ordinary clip can never produce an event.
"""

import json
import logging
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.schemas import (
    BoundingBox,
    EventCandidate,
    ReferenceBox,
    ReferenceEvent,
    ResearchCatalog,
    ResearchFrame,
    ResearchMoment,
    ResearchObject,
    ResearchReport,
    ResearchScenario,
    ScenarioSummary,
)
from ml.checkpoints import REPO_ROOT

logger = logging.getLogger(__name__)

RESEARCH_VERSION = "replay-v1"
APPROVED = REPO_ROOT / "ml" / "configs" / "research_drives.json"
BANNER = "OFFLINE SIMULATION / NOT FOR DRIVING"
DEFINITION = (
    "An object in the straight path of the car, at most 40 m away, that would be reached within "
    "5 seconds if both kept their present speed, for at least 3 analyzed frames. This is a "
    "teaching definition, not a safety threshold."
)
LIMITATIONS = [
    "Recorded test drives only. The results say nothing about safety and are not for driving.",
    "An event does not mean that a collision was predicted, likely or avoided.",
    "No marker does not mean that nothing was near. Objects are missed, and distances are often "
    "unavailable.",
    "The path is a straight strip in front of the car. It ignores turns, lanes and right of way.",
    "Distances assume a flat road and one known camera position. They are wrong on slopes.",
    "A rider and the bicycle are separate objects and can each have an event.",
]
ATTRIBUTION = "Pictures and labels: Argoverse 2 Sensor Dataset (Argo AI), CC BY-NC-SA 4.0."


@lru_cache
def approved() -> tuple[str, ...]:
    return tuple(json.loads(APPROVED.read_text(encoding="utf-8"))["test"])


def folder_of(settings: Settings, scenario_id: str) -> Path:
    if scenario_id not in approved():  # checked before any path is built from it
        raise ApiError(404, "unknown_scenario", "This is not an approved research scenario.")
    return settings.research_dir / scenario_id


def _name(scenario_id: str) -> str:
    return f"Test drive {approved().index(scenario_id) + 1}"


def _raw(settings: Settings, scenario_id: str) -> dict[str, Any]:
    path = folder_of(settings, scenario_id) / "scenario.json"
    try:
        content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ApiError(404, "no_recording", "This scenario has not been prepared yet.") from None
    except ValueError:
        logger.exception("could not read a research recording")
        raise _damaged() from None
    return content


def _damaged() -> ApiError:
    return ApiError(500, "invalid_recording", "A saved research recording is damaged.")


def _box(values: list[float]) -> BoundingBox:
    return BoundingBox(x_min=values[0], y_min=values[1], x_max=values[2], y_max=values[3])


def _moment(raw: dict[str, Any]) -> ResearchMoment:
    return ResearchMoment(
        frame_index=raw["frame"],
        timestamp_ms=round(raw["seconds"] * 1000),
        distance_m=raw["depth_m"],
        closing_mps=raw["closing_mps"],
    )


def _class_during(frames: list[dict[str, Any]], event: dict[str, Any]) -> str:
    """The class shown most often during the event. A track can change between car and truck."""
    shown = Counter(
        o["label"]
        for index in event["frames"]
        for o in frames[index]["objects"]
        if o["track_id"] == int(event["track"])
    )
    return str(shown.most_common(1)[0][0]) if shown else str(event["label"])


def load_scenario(settings: Settings, scenario_id: str) -> ResearchScenario:
    raw = _raw(settings, scenario_id)
    try:
        return _convert(raw, scenario_id)
    except (KeyError, IndexError, TypeError, ValidationError):
        logger.exception("could not read a research recording")
        raise _damaged() from None


def _convert(raw: dict[str, Any], scenario_id: str) -> ResearchScenario:
    if raw["scenario_id"] != scenario_id or raw["split"] != "test":
        raise KeyError("The recording belongs to another scenario")
    prediction, reference = raw["prediction"], raw["reference"]
    matched = {i: j for i, j in raw["comparison"]["matched"]}
    return ResearchScenario(
        scenario_id=scenario_id,
        name=_name(scenario_id),
        banner=BANNER,
        research_version=RESEARCH_VERSION,
        detector=raw["provenance"]["detector"],
        depth_model=raw["provenance"]["depth_model"],
        width=raw["width"],
        height=raw["height"],
        frames=[
            ResearchFrame(
                frame_index=index,
                timestamp_ms=round(frame["seconds"] * 1000),
                objects=[
                    ResearchObject(
                        track_id=o["track_id"],
                        label=o["label"],
                        confidence=o["confidence"],
                        box=_box(o["box"]),
                        distance_m=o["depth_m"],
                        unavailable_reason=o["reason"],
                    )
                    for o in frame["objects"]
                ],
            )
            for index, frame in enumerate(prediction["frames"])
        ],
        candidates=[
            EventCandidate(
                candidate_id=f"candidate-{i + 1}",
                track_id=int(e["track"]),
                object_class=_class_during(prediction["frames"], e),
                start=_moment(e["start"]),
                end=_moment(e["end"]),
                evidence_frames=e["frames"],
                matched_reference_id=f"reference-{matched[i] + 1}" if i in matched else None,
            )
            for i, e in enumerate(prediction["events"])
        ],
        references=[
            ReferenceEvent(
                reference_id=f"reference-{j + 1}",
                object_group=e["group"],
                start=_moment(e["start"]),
                end=_moment(e["end"]),
                evidence_frames=e["frames"],
                boxes=[
                    ReferenceBox(
                        frame_index=b["frame"], box=_box(b["box"]), distance_m=b["depth_m"]
                    )
                    for b in reference["boxes"][e["track"]]
                ],
                missed_reason=raw["comparison"]["missed"].get(str(j)),
            )
            for j, e in enumerate(reference["events"])
        ],
        limitations=LIMITATIONS,
    )


def load_catalog(settings: Settings) -> ResearchCatalog:
    scenarios = []
    for scenario_id in approved():
        if not (settings.research_dir / scenario_id / "scenario.json").exists():
            continue
        scenario = load_scenario(settings, scenario_id)
        scenarios.append(
            ScenarioSummary(
                scenario_id=scenario_id,
                name=scenario.name,
                frames=len(scenario.frames),
                duration_ms=scenario.frames[-1].timestamp_ms,
                candidates=len(scenario.candidates),
                references=len(scenario.references),
                matched=sum(c.matched_reference_id is not None for c in scenario.candidates),
            )
        )
    return ResearchCatalog(
        banner=BANNER,
        event_definition=DEFINITION,
        scenarios=scenarios,
        evaluation=_report(settings),
        limitations=LIMITATIONS,
        attribution=ATTRIBUTION,
    )


def _report(settings: Settings) -> ResearchReport | None:
    path = settings.reports_dir / f"{settings.research_report}.json"
    try:
        report = ResearchReport.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValidationError:
        logger.exception("could not read the research report")
        raise ApiError(500, "invalid_report", "The saved research report is damaged.") from None
    if report.split != "test":
        raise ApiError(500, "invalid_report", "The saved research report is not the test result.")
    return report


def frame_image(settings: Settings, scenario_id: str, index: int) -> bytes:
    path = folder_of(settings, scenario_id) / f"{index:04d}.jpg"
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise ApiError(404, "unknown_frame", "This frame does not exist.") from None
