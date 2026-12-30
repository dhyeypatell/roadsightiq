"""Find "closing in" events in distances over time, and compare predicted with reference events.

An event is a teaching definition, not a safety threshold: an object is in the car's straight path,
near, and would be reached soon if both kept their present speed. The same rule is applied to
reference distances (labels) and to camera estimates, but always in separate calls.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Place:
    """Where one object is in one analyzed frame."""

    frame: int
    seconds: float
    depth: float  # meters in front of the camera
    lateral: float  # meters to the right of the camera


@dataclass(frozen=True)
class EventRule:
    max_depth_m: float
    max_lateral_m: float
    max_seconds: float  # depth divided by closing speed
    min_speed_mps: float  # slower changes are hard to tell from noise
    window_seconds: float  # the speed is the slope of a line through this much history
    min_samples: int
    hold_frames: int  # the conditions must hold this long
    bridge_frames: int  # shorter interruptions do not end an event


@dataclass(frozen=True)
class Motion:
    frame: int
    seconds: float
    depth: float  # value of the fitted line, so single errors matter less
    lateral: float
    closing_mps: float  # positive while the distance shrinks


@dataclass(frozen=True)
class Event:
    track: str
    start: Motion
    end: Motion
    frames: tuple[int, ...]  # frames in which the conditions held


def motion(places: Sequence[Place], rule: EventRule) -> list[Motion]:
    """Distance and closing speed at each frame, using only that frame and earlier ones."""
    result = []
    for i, now in enumerate(places):
        recent = [p for p in places[: i + 1] if now.seconds - p.seconds <= rule.window_seconds]
        if len(recent) < rule.min_samples:
            continue
        times = np.array([p.seconds - now.seconds for p in recent])
        slope, depth = np.polyfit(times, [p.depth for p in recent], 1)
        lateral = float(np.median([p.lateral for p in recent]))
        result.append(Motion(now.frame, now.seconds, float(depth), lateral, float(-slope)))
    return result


def is_closing(m: Motion, rule: EventRule) -> bool:
    return (
        0 < m.depth <= rule.max_depth_m
        and abs(m.lateral) <= rule.max_lateral_m
        and m.closing_mps >= rule.min_speed_mps
        and m.depth / m.closing_mps <= rule.max_seconds
    )


def find_events(track: str, places: Sequence[Place], rule: EventRule) -> list[Event]:
    runs: list[list[Motion]] = []
    for m in motion(places, rule):
        if not is_closing(m, rule):
            continue
        if runs and m.frame - runs[-1][-1].frame <= rule.bridge_frames + 1:
            runs[-1].append(m)
        else:
            runs.append([m])
    return [
        Event(track, run[0], run[-1], tuple(m.frame for m in run))
        for run in runs
        if len(run) >= rule.hold_frames
    ]


def match_events(
    predicted: Sequence[Event],
    reference: Sequence[Event],
    same_object: dict[str, set[str]],
    tolerance_seconds: float,
) -> list[tuple[int, int]]:
    """Pair events of the same object that overlap in time, each used once, closest starts first.

    `same_object` maps a predicted track to the labeled objects its boxes were matched with.
    """
    options = sorted(
        (abs(p.start.seconds - r.start.seconds), i, j)
        for i, p in enumerate(predicted)
        for j, r in enumerate(reference)
        if r.track in same_object.get(p.track, set())
        and p.start.seconds <= r.end.seconds + tolerance_seconds
        and r.start.seconds <= p.end.seconds + tolerance_seconds
    )
    pairs: list[tuple[int, int]] = []
    for _, i, j in options:
        if all(i != a and j != b for a, b in pairs):
            pairs.append((i, j))
    return pairs
