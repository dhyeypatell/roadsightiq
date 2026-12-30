"""Give detections clip-local track IDs with ByteTrack.

ByteTrack predicts where each known object should be in the next frame (Kalman filter) and pairs the
predictions with the new boxes by overlap. Strong boxes are paired first. Weak boxes may then
continue a track but never start one, which helps with partly hidden objects.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

from ml.checkpoints import REPO_ROOT
from ml.geometry import iou
from ml.inference import Detection, prepare_ultralytics

TRACKING_CONFIG = REPO_ROOT / "ml" / "configs" / "tracking.yaml"

# Only similar objects may share a track. A truck may be called a car in the next frame without
# losing its ID, but a rider's ID can never jump to the motorcycle whose box overlaps it.
GROUPS = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "person": "person",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "traffic_light": "traffic_light",
}


@dataclass(frozen=True)
class TrackingConfig:
    high_threshold: float
    low_threshold: float
    new_track_threshold: float
    match_threshold: float
    lost_seconds: float
    duplicate_iou: float  # 1 turns the duplicate check off


def load_tracking_config(path: Path = TRACKING_CONFIG) -> TrackingConfig:
    return TrackingConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


class _Boxes:
    """The small part of Ultralytics' box container that its tracker reads."""

    def __init__(self, xywh: Any, conf: Any, cls: Any) -> None:
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: Any) -> "_Boxes":
        return _Boxes(self.xywh[mask], self.conf[mask], self.cls[mask])


def without_duplicates(detections: list[Detection], limit: float) -> list[int]:
    """Indices to track. If two boxes of a group overlap more than `limit`, keep the stronger.

    The detector sometimes marks one object as both a bus and a truck; it should get one ID.
    """
    kept: list[int] = []
    for i in sorted(range(len(detections)), key=lambda i: -detections[i].confidence):
        if all(
            GROUPS[detections[i].label] != GROUPS[detections[k].label]
            or iou(detections[i].box, detections[k].box) <= limit
            for k in kept
        ):
            kept.append(i)
    return sorted(kept)


class ClipTracker:
    """Tracks one clip. Make a new one for every clip, so IDs never carry over."""

    def __init__(self, config: TrackingConfig, fps: float, width: int, height: int) -> None:
        prepare_ultralytics()
        from ultralytics.trackers.byte_tracker import BYTETracker

        settings = SimpleNamespace(
            track_high_thresh=config.high_threshold,
            track_low_thresh=config.low_threshold,
            new_track_thresh=config.new_track_threshold,
            match_thresh=config.match_threshold,
            track_buffer=max(1, round(config.lost_seconds * fps)),
            fuse_score=True,
        )
        self._duplicate_iou = config.duplicate_iou
        self._scale = np.array([width, height, width, height], dtype=float)
        self._trackers = {group: BYTETracker(settings) for group in dict.fromkeys(GROUPS.values())}
        self._ids: dict[tuple[str, int], int] = {}

    def update(self, detections: list[Detection]) -> list[int | None]:
        """Return one ID (or None) per detection. Call once per analyzed frame, also when empty."""
        result: list[int | None] = [None] * len(detections)
        usable = without_duplicates(detections, self._duplicate_iou)
        for group, tracker in self._trackers.items():
            members = [i for i in usable if GROUPS[detections[i].label] == group]
            corners = np.array([detections[i].box for i in members], dtype=float).reshape(-1, 4)
            corners = corners * self._scale
            size = corners[:, 2:] - corners[:, :2]
            boxes = _Boxes(
                np.hstack([corners[:, :2] + size / 2, size]),
                np.array([detections[i].confidence for i in members], dtype=float),
                np.array([detections[i].class_id for i in members], dtype=float),
            )
            for row in tracker.update(boxes):
                # Each group counts from 1, so number the pairs again for the whole clip.
                track_id = self._ids.setdefault((group, int(row[4])), len(self._ids) + 1)
                result[members[int(row[7])]] = track_id
        return result
