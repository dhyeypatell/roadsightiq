"""Reports of small hand-made clips, compared with values worked out by hand."""

from datetime import UTC, datetime

import pytest

from backend.app.schemas import (
    BoundingBox,
    FrameResult,
    Prediction,
    SceneReport,
    TrackedPrediction,
    TrackerInfo,
    VideoInfo,
    VideoJob,
)
from backend.app.services.report import build_report
from backend.app.services.review_candidates import spread
from ml.taxonomy import PROJECT_ID


def seen(
    label: str, confidence: float, track: int | None, x: float = 0.1, y: float = 0.4
) -> TrackedPrediction:
    box = BoundingBox(x_min=x, y_min=y, x_max=x + 0.1, y_max=y + 0.1)
    return TrackedPrediction(
        class_id=PROJECT_ID[label], label=label, confidence=confidence, box=box, track_id=track
    )


def untracked(p: TrackedPrediction) -> Prediction:
    return Prediction(class_id=p.class_id, label=p.label, confidence=p.confidence, box=p.box)


def make(
    *content: list[TrackedPrediction],
    times: list[float] | None = None,
    other: list[list[TrackedPrediction]] | None = None,
) -> tuple[VideoJob, list[FrameResult]]:
    frames = [
        FrameResult(
            frame_index=i,
            timestamp_ms=times[i] if times else i * 200,
            width=100,
            height=50,
            predictions=predictions,
            inference_ms=1,
            comparison=[untracked(p) for p in other[i]] if other else None,
        )
        for i, predictions in enumerate(content)
    ]
    job = VideoJob(
        job_id="j",
        state="completed",
        model_id="finetuned",
        model_version="v",
        candidate_threshold=0.05,
        comparison_model_id="baseline" if other else None,
        comparison_model_version="b" if other else None,
        video=VideoInfo(codec="h264", width=100, height=50, duration_ms=None, source_fps=None),
        tracker=TrackerInfo(
            name="t",
            high_threshold=0,
            low_threshold=0,
            new_track_threshold=0,
            match_threshold=0,
            lost_seconds=1,
            duplicate_iou=1,
        ),
        sample_fps_requested=5,
        sample_fps_effective=5,
        processed_frames=len(frames),
        expected_frames=None,
        failed_frames=2,
        processing_ms=1,
        warnings=["w"],
        error=None,
        summary=None,
        created_at=datetime.now(UTC),
        expires_at=None,
    )
    return job, frames


def rules(report: SceneReport) -> list[str]:
    return [c.rule for c in report.review_candidates]


def test_counts_match_a_hand_calculation() -> None:
    report = build_report(
        *make(
            [seen("car", 0.9, 1), seen("car", 0.8, 2, 0.5)],
            [seen("car", 0.7, 1), seen("person", 0.6, 3, 0.8), seen("car", 0.2, 2, 0.5)],
            [],
            [seen("car", 0.25, 1)],
        )
    )
    car, person = report.composition
    # 2 + 1 + 0 + 1 cars in 4 frames. The 0.20 box is below the report threshold of 0.25.
    assert (car.label, car.detections, car.frames_with_class) == ("car", 4, 3)
    assert car.mean_per_frame == 1
    assert (car.peak_count, car.peak_evidence.frame_index) == (2, 0)
    assert (person.detections, person.mean_per_frame, person.peak_evidence.timestamp_ms) == (
        1,
        0.25,
        200,
    )
    counts = [f.counts for f in report.timeline]
    assert counts == [{"car": 2}, {"car": 1, "person": 1}, {}, {"car": 1}]
    assert report.coverage.frames_without_detections == 1
    assert (report.coverage.failed_frames, report.coverage.warnings) == (2, ["w"])


def test_track_history() -> None:
    track = [
        [seen("car", 0.5, 7, 0.0)],
        [seen("truck", 0.9, 7, 0.4)],
        [],
        [seen("car", 0.7, 7, 0.45)],
        [seen("car", 0.6, 7, 0.8)],
    ]
    report = build_report(*make(*track))
    (history,) = report.observations
    assert (history.track_id, history.label) == (7, "car")
    assert history.frames_by_label == {"car": 3, "truck": 1}
    assert (history.first_observed_ms, history.last_observed_ms) == (0, 800)
    assert history.observed_frames == 4  # not 5: the empty frame does not count
    assert history.confidence_median == pytest.approx(0.65)
    assert (history.confidence_min, history.confidence_max) == (0.5, 0.9)
    assert history.image_regions_observed == ["left", "center", "right"]
    assert [e.frame_index for e in history.evidence] == [0, 1, 4]  # first, best, last
    assert [(c.from_region, c.to_region) for c in report.region_changes] == [
        ("left", "center"),
        ("center", "right"),
    ]
    assert [e.frame_index for e in report.region_changes[1].evidence] == [3, 4]


def test_every_reference_points_to_a_real_frame_and_box() -> None:
    job, frames = make(
        [seen("car", 0.9, 1), seen("bus", 0.3, None, 0.6)],
        [seen("car", 0.9, 1), seen("person", 0.9, 2, 0.8)],
        [seen("car", 0.9, 1)],
        [seen("car", 0.9, 3, 0.12)],
        [seen("car", 0.9, 3, 0.12)],
        times=[0, 200, 400, 900, 1100],
        other=[[], [], [seen("truck", 0.95, None, 0.7)], [], []],
    )
    report = build_report(job, frames)
    times = {f.frame_index: f.timestamp_ms for f in frames}
    references = [
        *(e for s in report.summary for e in s.evidence),
        *(e for o in report.observations for e in o.evidence),
        *(e for c in report.review_candidates for e in c.evidence),
    ]
    assert references
    assert all(times[e.frame_index] == e.timestamp_ms for e in references)
    assert set(rules(report)) == set(report.candidates_found)  # every rule found something
    for candidate in report.review_candidates:
        for p in candidate.predictions:
            frame = frames[p.frame_index]
            source = frame.predictions if p.model_id == "finetuned" else frame.comparison or []
            expected = (p.label, p.confidence, p.box)
            assert expected in [(q.label, q.confidence, q.box) for q in source]


def test_empty_clip_does_not_claim_an_empty_road() -> None:
    report = build_report(*make([], []))
    assert (report.composition, report.observations, report.review_candidates) == ([], [], [])
    assert "does not mean that none was there" in report.summary[1].text


def test_single_frame() -> None:
    report = build_report(*make([seen("car", 0.9, 1)]))
    assert report.coverage.gaps == []
    assert rules(report) == []


def test_gap_is_reported_as_unknown() -> None:
    report = build_report(*make([], [], [], [], times=[0, 200, 1400, 1600]))
    (gap,) = report.coverage.gaps
    assert (gap.before.timestamp_ms, gap.after.timestamp_ms) == (200, 1400)
    assert "unknown" in report.summary[-1].text


def test_low_confidence_gives_one_candidate_per_object() -> None:
    weak = [seen("person", c, None, 0.5) for c in (0.26, 0.33, 0.27)]
    report = build_report(*make(*[[p, seen("car", 0.9, 1)] for p in weak]))
    (candidate,) = report.review_candidates
    assert candidate.rule == "low_confidence"
    assert candidate.predictions[0].confidence == 0.33
    assert "0.27 in 3 frames" in candidate.reason


def test_short_track_but_not_at_the_ends_of_the_clip() -> None:
    short = seen("car", 0.9, 1)
    assert rules(build_report(*make([], [short], [short], []))) == ["short_track"]
    assert rules(build_report(*make([short], [short], [], []))) == []
    assert rules(build_report(*make([], [short], [short], [short], []))) == []


def test_broken_track_needs_the_same_place_group_and_a_short_wait() -> None:
    def ids(x: float = 0.12, label: str = "truck", wait: int = 1) -> list[str]:
        first = [[seen("car", 0.9, 1)]] * 3
        second = [[seen(label, 0.9, 2, x)]] * 3
        return rules(build_report(*make(*first, *[[]] * wait, *second)))

    assert ids() == ["broken_track"]
    assert ids(x=0.5) == ids(label="person") == ids(wait=9) == []


def test_models_are_compared_on_the_same_frame() -> None:
    car, bus = seen("car", 0.9, 1), seen("bus", 0.9, None, 0.6)
    report = build_report(*make([car], [car], [car], other=[[car], [car, bus], [bus]]))
    assert set(rules(report)) == {"model_disagreement"}
    first = [c.predictions[0] for c in report.review_candidates]
    assert [(p.model_id, p.label) for p in first] == [("baseline", "bus"), ("finetuned", "car")]
    assert "model_disagreement" not in build_report(*make([car])).candidates_found


def test_ids_are_unique_and_repeatable() -> None:
    twins = [seen("car", 0.3, None), seen("truck", 0.3, None)]
    ids = [c.candidate_id for c in build_report(*make([], twins, [])).review_candidates]
    assert len(set(ids)) == 2
    assert ids == [c.candidate_id for c in build_report(*make([], twins, [])).review_candidates]


def test_limit_spreads_candidates_over_the_clip() -> None:
    report = build_report(*make(*[[seen("car", 0.3, i)] for i in range(1, 41)]))
    weak = [c for c in report.review_candidates if c.rule == "low_confidence"]
    assert (len(weak), report.candidates_found["low_confidence"]) == (20, 40)
    assert [c.evidence[0].frame_index for c in spread(weak, 4)] == [0, 10, 20, 30]


def test_no_safety_or_driving_language() -> None:
    report = build_report(*make([seen("person", 0.3, 1)], [], [seen("car", 0.9, 2)]))
    reasons = [c.reason for c in report.review_candidates]
    text = " ".join([*(s.text for s in report.summary), *reasons]).lower()
    assert not any(word in text for word in ("danger", "risk", "safe", "brake", "warning", "lane"))
