"""Camera-only distance estimates and event candidates for one recorded drive (M7 research).

`predict_drive` receives pictures, their times and the camera calibration. It has no access to
labels or LiDAR data. `reference_events` reads only labels. The two meet in `ml.evaluate_research`.
"""

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.argoverse import Camera, LabeledFrame
from ml.checkpoints import REPO_ROOT
from ml.events import Event, EventRule, Place, find_events
from ml.geometry import Box
from ml.inference import Detection
from ml.spatial import box_relative, fit_scale, flat_road, road_samples, to_meters
from ml.tracking import GROUPS, ClipTracker

RESEARCH_CONFIG = REPO_ROOT / "ml" / "configs" / "research.yaml"
FPS = 5.0


@dataclass(frozen=True)
class EstimateSettings:
    ground_z_m: float
    road_reach_m: tuple[float, float]
    max_method_ratio: float
    max_depth_m: float


@dataclass(frozen=True)
class ResearchConfig:
    estimate: EstimateSettings
    candidate_rule: EventRule
    reference_rule: EventRule
    scoring: dict[str, float]
    raw: dict[str, Any]


@dataclass(frozen=True)
class ObjectEstimate:
    track_id: int | None
    label: str
    confidence: float
    box: Box
    relative: float  # depth model output: larger is nearer, no unit
    flat_m: float | None
    combined_m: float | None
    side: float  # meters to the right per meter of depth: the direction to the object
    depth_m: float | None  # the reported distance, or None with a reason
    lateral_m: float | None
    reason: str | None


@dataclass(frozen=True)
class FrameEstimate:
    seconds: float
    objects: list[ObjectEstimate]
    scale: tuple[float, float] | None
    detect_ms: float
    depth_ms: float


def load_research_config(path: Path = RESEARCH_CONFIG) -> ResearchConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    estimate = {**raw["estimate"], "road_reach_m": tuple(raw["estimate"]["road_reach_m"])}
    return ResearchConfig(
        EstimateSettings(**estimate),
        EventRule(**raw["candidate_rule"]),
        EventRule(**raw["reference_rule"]),
        raw["scoring"],
        raw,
    )


def report_depth(
    flat: float | None, combined: float | None, cut_off: bool, settings: EstimateSettings
) -> tuple[float | None, str | None]:
    """The distance to report, or the reason why there is none."""
    if cut_off:
        return None, "cut_off_by_picture"
    if flat is None:
        return None, "above_horizon"
    if combined is None:
        return None, "no_road_scale"
    if max(flat, combined) / min(flat, combined) > settings.max_method_ratio:
        return None, "methods_disagree"
    if flat > settings.max_depth_m:
        return None, "too_far"
    return flat, None


def estimate_objects(
    camera: Camera,
    detections: Sequence[Detection],
    ids: Sequence[int | None],
    relative: Any,
    settings: EstimateSettings,
) -> tuple[list[ObjectEstimate], tuple[float, float] | None]:
    ground = settings.ground_z_m
    boxes = [d.box for d in detections if d.confidence >= 0.1]
    scale = fit_scale(*road_samples(camera, relative, boxes, ground, settings.road_reach_m))
    objects = []
    for found, track_id in zip(detections, ids, strict=True):
        if GROUPS[found.label] == "traffic_light" or found.confidence < 0.1:
            continue  # traffic lights do not stand on the road
        nearness = box_relative(relative, found.box)
        flat = flat_road(camera, found.box, ground)
        combined = to_meters(nearness, scale)
        depth, reason = report_depth(flat, combined, found.box[3] > 0.995, settings)
        middle = (found.box[0] + found.box[2]) / 2 * camera.width
        slope = float((middle - camera.matrix[0, 2]) / camera.matrix[0, 0])
        lateral = None if depth is None else slope * depth
        objects.append(
            ObjectEstimate(
                track_id,
                found.label,
                found.confidence,
                found.box,
                nearness,
                flat,
                combined,
                slope,
                depth,
                lateral,
                reason,
            )
        )
    return objects, scale


def predict_drive(
    images: Sequence[Path],
    seconds: Sequence[float],
    camera: Camera,
    settings: EstimateSettings,
    tracker: ClipTracker,
    detect: Callable[[Any], tuple[list[Detection], float]],
    depth: Callable[[Any], Any],
    keep: Callable[[int, Any, Any], None] | None = None,
) -> list[FrameEstimate]:
    """Run detector, tracker and depth model. `keep` receives (index, picture, relative depth)."""
    import cv2

    frames = []
    for index, (path, moment) in enumerate(zip(images, seconds, strict=True)):
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError(f"Unreadable picture: {path.name}")
        detections, detect_ms = detect(pixels)
        ids = tracker.update(detections)
        started = time.perf_counter()
        relative = depth(pixels)
        depth_ms = (time.perf_counter() - started) * 1000
        objects, scale = estimate_objects(camera, detections, ids, relative, settings)
        frames.append(FrameEstimate(moment, objects, scale, detect_ms, depth_ms))
        if keep:
            keep(index, pixels, relative)
    return frames


def candidate_events(
    frames: Sequence[FrameEstimate], rule: EventRule, method: str = "depth_m"
) -> list[Event]:
    """Predicted events. `method` picks the distance: the reported one, or one method alone."""
    tracks: dict[int, list[Place]] = defaultdict(list)
    for index, frame in enumerate(frames):
        for found in frame.objects:
            depth = getattr(found, method)
            if found.track_id is None or depth is None or found.reason == "cut_off_by_picture":
                continue
            place = Place(index, frame.seconds, depth, found.side * depth)
            tracks[found.track_id].append(place)
    return [e for t, places in tracks.items() for e in find_events(str(t), places, rule)]


def usable(label: Any, limits: dict[str, Any]) -> bool:
    """Labels of very small or hardly measured objects are too uncertain to serve as reference."""
    height = label.box[3] - label.box[1]
    return bool(height >= limits["min_height_px"] and label.points >= limits["min_lidar_points"])


def reference_places(
    frames: Sequence[LabeledFrame], seconds: Sequence[float], limits: dict[str, Any]
) -> dict[str, list[Place]]:
    tracks: dict[str, list[Place]] = defaultdict(list)
    for index, (frame, moment) in enumerate(zip(frames, seconds, strict=True)):
        for label in frame.labels:
            if usable(label, limits):
                tracks[label.track].append(Place(index, moment, label.near, label.lateral))
    return dict(tracks)


def reference_events(places: dict[str, list[Place]], rule: EventRule) -> list[Event]:
    return [e for track, seen in places.items() for e in find_events(track, seen, rule)]


def seconds_of(frames: Sequence[LabeledFrame]) -> list[float]:
    return [(f.timestamp_ns - frames[0].timestamp_ns) / 1e9 for f in frames]


def median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if len(values) else None
