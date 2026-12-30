from importlib.util import find_spec

import pytest

from ml.inference import Detection
from ml.taxonomy import PROJECT_CLASSES, PROJECT_ID
from ml.tracking import GROUPS, ClipTracker, load_tracking_config, without_duplicates

CONFIG = load_tracking_config()
needs_ml = pytest.mark.skipif(find_spec("lap") is None, reason="ml group not installed")


def at(x: float, label: str = "car", confidence: float = 0.9, y: float = 0.5) -> Detection:
    return Detection(PROJECT_ID[label], label, confidence, (x, y, x + 0.1, y + 0.1))


def new_tracker() -> ClipTracker:
    return ClipTracker(CONFIG, 5, 1000, 1000)


def test_every_class_has_a_group() -> None:
    assert GROUPS.keys() == set(PROJECT_CLASSES)


@needs_ml
def test_moving_objects_keep_their_ids() -> None:
    tracker = new_tracker()
    seen = [tracker.update([at(0.1 + 0.02 * i), at(0.8 - 0.02 * i, y=0.1)]) for i in range(8)]
    assert seen == [[1, 2]] * 8


@needs_ml
def test_order_of_detections_does_not_matter() -> None:
    tracker = new_tracker()
    tracker.update([at(0.1), at(0.7)])
    assert tracker.update([at(0.71), at(0.11)]) == [2, 1]


@needs_ml
def test_weak_boxes_continue_a_track_but_never_start_one() -> None:
    tracker = new_tracker()
    assert tracker.update([at(0.1), at(0.7, confidence=0.15)]) == [1, None]
    assert tracker.update([at(0.11, confidence=0.15), at(0.7, confidence=0.15)]) == [1, None]


@needs_ml
def test_short_gap_keeps_the_id_and_a_long_gap_does_not() -> None:
    for gap, same in ((3, True), (12, False)):
        tracker = new_tracker()
        for _ in range(3):
            tracker.update([at(0.4)])
        for _ in range(gap):
            assert tracker.update([]) == []
        tracker.update([at(0.4)])  # a new object is confirmed in its second frame
        assert (tracker.update([at(0.4)]) == [1]) is same


@needs_ml
def test_vehicle_class_may_change_but_people_and_vehicles_never_swap() -> None:
    tracker = new_tracker()
    assert tracker.update([at(0.4), at(0.4, "person")]) == [1, 2]
    assert tracker.update([at(0.4, "truck"), at(0.4, "person")]) == [1, 2]
    assert tracker.update([at(0.4, "person")]) == [2]


@needs_ml
def test_new_clip_starts_from_one() -> None:
    first = new_tracker()
    first.update([at(0.1), at(0.5)])
    second = new_tracker()
    assert second.update([at(0.8)]) == [1]
    assert first.update([at(0.1), at(0.5)]) == [1, 2]


def test_duplicates_keep_the_stronger_box_of_a_group() -> None:
    found = [at(0.1, "truck", 0.5), at(0.1, "bus", 0.6), at(0.1, "person"), at(0.7)]
    assert without_duplicates(found, 0.7) == [1, 2, 3]
    assert without_duplicates(found, 1.0) == [0, 1, 2, 3]
