"""Hand-worked checks of the M7 geometry, event rule and scoring. No model or data is needed."""

import inspect
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ml.argoverse import Camera, Label, LabeledFrame, load_lidar, project
from ml.checkpoints import CheckpointError, verify
from ml.depth import DepthSpec, input_size, load_depth_spec
from ml.evaluate_research import lidar_errors, pair_labels, score_events, why_missed
from ml.events import Event, EventRule, Motion, Place, find_events, match_events, motion
from ml.inference import Detection
from ml.prepare_research import too_close
from ml.research import (
    EstimateSettings,
    ObjectEstimate,
    candidate_events,
    estimate_objects,
    load_research_config,
    predict_drive,
    report_depth,
)
from ml.spatial import fit_scale, flat_road, road_depth, road_samples, to_meters

# A camera 1.5 m above the car's origin that looks straight ahead: x right, y down, z forward.
MOUNT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]], dtype=float)
CAMERA = Camera(MOUNT, np.array([[1000.0, 0, 500], [0, 1000, 500], [0, 0, 1]]), 1000, 1000)
RULE = EventRule(40, 2, 5, 1, 1.0, 4, 3, 2)
SETTINGS = EstimateSettings(-0.5, (5, 40), 1.3, 60)  # the camera is 2 m above the road


def approach(start: float, speed: float, frames: int, lateral: float = 0.0) -> list[Place]:
    return [Place(i, i / 5, start - speed * i / 5, lateral) for i in range(frames)]


def test_flat_road_depth_follows_similar_triangles() -> None:
    # A point 2 m below the camera and 10 m away appears 1000 * 2 / 10 = 200 pixels below center.
    assert float(road_depth(CAMERA, 500, 700, -0.5)) == pytest.approx(10)
    assert math.isnan(float(road_depth(CAMERA, 500, 500, -0.5)))  # the horizon
    assert flat_road(CAMERA, (0.4, 0.3, 0.6, 0.7), -0.5) == pytest.approx(10)
    assert flat_road(CAMERA, (0.4, 0.1, 0.6, 0.4), -0.5) is None  # above the horizon
    assert flat_road(CAMERA, (0.4, 0.1, 0.6, 1.0), -0.5) is None  # its foot is not visible


def relative_picture(scale: float, offset: float) -> np.ndarray:
    """What a perfect depth model would return for an empty flat road and distant sky."""
    v, u = np.mgrid[0:200, 0:200]
    depth = road_depth(CAMERA, (u + 0.5) * 5, (v + 0.5) * 5, -0.5)
    return np.asarray((np.nan_to_num(1 / depth) - offset) / scale)


def test_scale_is_recovered_from_the_road_despite_an_undetected_object() -> None:
    relative = relative_picture(0.02, 0.01)
    fit = fit_scale(*road_samples(CAMERA, relative, [], -0.5, (5, 40)))
    assert fit == pytest.approx((0.02, 0.01), rel=1e-6)
    relative[112:125, 97:103] += 3  # something nearer than the road that nothing detected
    fit = fit_scale(*road_samples(CAMERA, relative, [], -0.5, (5, 40)))
    assert fit is not None
    assert to_meters((1 / 20 - 0.01) / 0.02, fit) == pytest.approx(20, rel=0.05)


def test_no_scale_without_road_or_with_reversed_depth() -> None:
    relative = relative_picture(0.02, 0.01)
    assert fit_scale(*road_samples(CAMERA, relative, [(0, 0, 1, 1)], -0.5, (5, 40))) is None
    assert fit_scale(*road_samples(CAMERA, -relative, [], -0.5, (5, 40))) is None
    assert to_meters(1.0, None) is None
    assert to_meters(-5.0, (0.02, 0.01)) is None  # behind infinity


def test_unavailable_distances_carry_a_reason_and_are_never_zero() -> None:
    assert report_depth(10, 11, False, SETTINGS) == (10, None)
    assert report_depth(10, 11, True, SETTINGS) == (None, "cut_off_by_picture")
    assert report_depth(None, 11, False, SETTINGS) == (None, "above_horizon")
    assert report_depth(10, None, False, SETTINGS) == (None, "no_road_scale")
    assert report_depth(10, 14, False, SETTINGS) == (None, "methods_disagree")
    assert report_depth(70, 71, False, SETTINGS) == (None, "too_far")


def test_estimates_skip_traffic_lights_and_keep_the_reason() -> None:
    found = [
        Detection(0, "car", 0.9, (0.45, 0.5, 0.55, 0.7)),
        Detection(6, "traffic_light", 0.9, (0.1, 0.1, 0.2, 0.2)),
    ]
    relative = relative_picture(0.02, 0.01)
    relative[100:140, 90:110] = (1 / 10 - 0.01) / 0.02
    objects, _ = estimate_objects(CAMERA, found, [4, None], relative, SETTINGS)
    assert len(objects) == 1
    assert objects[0].depth_m == pytest.approx(10)
    assert objects[0].combined_m == pytest.approx(10, rel=0.01)
    assert objects[0].lateral_m == pytest.approx(0)
    relative[100:140, 90:110] = (1 / 30 - 0.01) / 0.02
    objects, _ = estimate_objects(CAMERA, found, [4, None], relative, SETTINGS)
    assert (objects[0].depth_m, objects[0].reason) == (None, "methods_disagree")


def test_speed_uses_only_the_past_and_needs_enough_samples() -> None:
    seen = motion(approach(30, 5, 10), RULE)
    assert seen[0].frame == 3  # the fourth sample is the first with a speed
    assert seen[0].closing_mps == pytest.approx(5)
    assert seen[0].depth == pytest.approx(27)
    jump = [*approach(30, 5, 9), Place(9, 1.8, 100, 0)]
    assert motion(jump, RULE)[:-1] == motion(jump[:-1], RULE)


def test_event_rule() -> None:
    # 5 m/s: within five seconds once the distance is at most 25 m. After 1.0 s it is 24.9 m.
    [event] = find_events("a", approach(29.9, 5, 20), RULE)
    assert (event.start.frame, event.end.frame) == (5, 19)
    assert find_events("a", approach(30, 5, 20, lateral=2.5), RULE) == []  # beside the path
    assert find_events("a", approach(10, 0, 20), RULE) == []  # near, but not closing
    assert find_events("a", approach(10, -3, 20), RULE) == []  # moving away
    assert find_events("a", approach(100, 25, 10), RULE) == []  # too far
    assert find_events("a", approach(30, 5, 7), RULE) == []  # held for two frames only
    assert find_events("a", [], RULE) == []


def test_short_interruptions_do_not_split_an_event() -> None:
    places = approach(20, 2, 48)
    short = [p for p in places if p.frame not in (30, 31)]
    long = [p for p in places if not 30 <= p.frame <= 34]
    assert len(find_events("a", places, RULE)) == 1
    assert len(find_events("a", short, RULE)) == 1
    assert len(find_events("a", long, RULE)) == 2


def event(track: str, start: float, end: float) -> Event:
    first, last = (Motion(round(s * 5), s, 10, 0, 5) for s in (start, end))
    return Event(track, first, last, tuple(range(first.frame, last.frame + 1)))


def test_matching_needs_the_same_object_and_time_and_uses_each_event_once() -> None:
    reference = [event("x", 2, 4), event("y", 10, 11)]
    same = {"1": {"x"}, "2": {"x"}, "3": {"y"}, "4": {"z"}}
    predicted = [event("1", 2.4, 3), event("2", 3.2, 5), event("3", 11.4, 12), event("4", 2, 4)]
    assert match_events(predicted, reference, same, 0.5) == [(0, 0), (2, 1)]
    assert match_events(predicted, reference, same, 0.3) == [(0, 0)]
    counts, _ = score_events(predicted, reference, same, 0.5)
    assert {k: v for k, v in counts.items() if k != "start_error_s"} == {
        "candidates": 4,
        "reference": 2,
        "matched": 2,
        "missed": 0,
        "false": 2,
        "false_same_object": 1,
    }
    assert counts["start_error_s"] == pytest.approx([0.4, 1.4])
    assert score_events([], reference, same, 0.5)[0]["missed"] == 2
    assert score_events(predicted, [], same, 0.5)[0]["false"] == 4


def estimate(track: int | None, depth: float | None, side: float = 0.0) -> ObjectEstimate:
    lateral = None if depth is None else depth * side
    reason = None if depth is not None else "methods_disagree"
    box = (0.4, 0.4, 0.6, 0.6)
    return ObjectEstimate(track, "car", 0.9, box, 1, 20, 20, side, depth, lateral, reason)


def test_unavailable_or_untracked_objects_never_become_candidates() -> None:
    from ml.research import FrameEstimate

    def drive(track: int | None, known: bool) -> list[FrameEstimate]:
        return [
            FrameEstimate(p.seconds, [estimate(track, p.depth if known else None)], None, 1, 1)
            for p in approach(20, 4, 20)
        ]

    assert len(candidate_events(drive(1, True), RULE)) == 1
    assert candidate_events(drive(None, True), RULE) == []
    assert candidate_events(drive(1, False), RULE) == []


def test_why_missed() -> None:
    target = event("x", 1, 2)
    assert why_missed(target, {}) == "object not detected or matched"
    assert why_missed(target, {"x": [estimate(None, 5)] * 4}) == "object not tracked"
    assert why_missed(target, {"x": [estimate(1, None)] * 4}) == "distance unavailable"
    assert why_missed(target, {"x": [estimate(1, 5)] * 4}) == "distances did not meet the rule"


def test_prediction_cannot_receive_reference_data() -> None:
    allowed = {
        *("images", "seconds", "camera", "settings", "tracker", "detect", "depth", "keep"),
    }
    assert set(inspect.signature(predict_drive).parameters) == allowed
    source = (Path(inspect.getfile(estimate_objects)).parent / "spatial.py").read_text("utf-8")
    assert "import" in source
    for name in ("Label", "load_lidar", "load_drive", "read_rows"):
        assert name not in source


def test_label_pairs_and_lidar_errors() -> None:
    labels = [
        Label("x", "vehicle", (400, 400, 600, 600), 1, 10, 9, 9.0),
        Label("y", "person", (400, 400, 600, 600), 1, 10, 9, 9.0),
    ]
    frame = LabeledFrame(Path("a.jpg"), 0, labels)
    rules = {"match_iou": {"vehicle": 0.5, "person": 0.3, "two_wheeler": 0.3}}
    weaker = replace(estimate(2, 9), confidence=0.5)
    assert pair_labels([weaker, estimate(1, 9)], frame, (1000, 1000), rules) == {1: 0}
    points = np.array([[10.0, 10, 10], [10, 10, 20], [10, 10, 100]])  # the last one is too far
    errors = lidar_errors(points, np.full((10, 10), 5.0), (0.02, 0.0), (100, 100))
    assert errors == pytest.approx({"abs_rel": 0.25, "within_25": 0.5})


def test_lidar_without_a_sweep_is_empty(tmp_path: Path) -> None:
    assert load_lidar(tmp_path, CAMERA, LabeledFrame(Path("a"), 0, [], 5)).shape == (0, 3)
    assert project(np.full((8, 3), -1.0), CAMERA.matrix) is None


def test_depth_model_is_pinned_and_checked(tmp_path: Path) -> None:
    spec = load_depth_spec()
    assert (spec.license, spec.path.suffix, len(spec.sha256)) == ("Apache-2.0", ".safetensors", 64)
    assert input_size(1550, 2048, spec) == (518, 686)
    wrong: DepthSpec = replace(spec, path=tmp_path / "model.safetensors")
    wrong.path.write_bytes(b"not the model")
    with pytest.raises(CheckpointError):
        verify(wrong)


def test_frozen_settings_and_route_check() -> None:
    config = load_research_config()
    reference = config.reference_rule
    assert (reference.max_depth_m, reference.max_lateral_m, reference.max_seconds) == (40, 2, 5)
    path = np.array([[0.0, 0], [100, 0]])
    assert too_close(path, np.array([[100.0, 30]]), 50)
    assert not too_close(path, np.array([[200.0, 0]]), 50)
