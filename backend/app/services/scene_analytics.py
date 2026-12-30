"""Turn the saved predictions of a clip into a report. Nothing here looks at pixels or guesses.

Every number is counted from predictions at or above one fixed threshold, so a reader can repeat it
from the exported frames. The display filters of the interface have no influence.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from statistics import median

from backend.app.schemas import (
    AnalysisSettings,
    ClassComposition,
    Coverage,
    CoverageGap,
    Evidence,
    FrameCounts,
    FrameResult,
    ImageRegion,
    RegionChange,
    Statement,
    TrackedPrediction,
    TrackObservation,
    VideoJob,
)

type Sighting = tuple[FrameResult, TrackedPrediction]


def evidence(frame: FrameResult) -> Evidence:
    return Evidence(frame_index=frame.frame_index, timestamp_ms=frame.timestamp_ms)


def reported(frame: FrameResult, settings: AnalysisSettings) -> list[TrackedPrediction]:
    return [p for p in frame.predictions if p.confidence >= settings.report_threshold]


def region(prediction: TrackedPrediction) -> ImageRegion:
    """Third of the picture that holds the box center. This is not a lane or a distance."""
    center = (prediction.box.x_min + prediction.box.x_max) / 2
    return "left" if center < 1 / 3 else "center" if center <= 2 / 3 else "right"


def coverage(job: VideoJob, frames: Sequence[FrameResult], settings: AnalysisSettings) -> Coverage:
    steps = [(a, b, b.timestamp_ms - a.timestamp_ms) for a, b in pairwise(frames)]
    normal = median(step for _, _, step in steps) if steps else 0
    return Coverage(
        processed_frames=len(frames),
        expected_frames=job.expected_frames,
        failed_frames=job.failed_frames,
        first_ms=frames[0].timestamp_ms,
        last_ms=frames[-1].timestamp_ms,
        sample_fps_effective=job.sample_fps_effective,
        frames_without_detections=sum(not reported(f, settings) for f in frames),
        gaps=[
            CoverageGap(before=evidence(a), after=evidence(b))
            for a, b, step in steps
            if step > settings.gap_factor * normal
        ],
        warnings=job.warnings,
    )


def count_frames(frames: Sequence[FrameResult], settings: AnalysisSettings) -> list[FrameCounts]:
    return [
        FrameCounts(
            frame_index=f.frame_index,
            timestamp_ms=f.timestamp_ms,
            counts=dict(Counter(p.label for p in reported(f, settings)).most_common()),
        )
        for f in frames
    ]


def composition(timeline: Sequence[FrameCounts]) -> list[ClassComposition]:
    totals: Counter[str] = Counter()
    for frame in timeline:
        totals.update(frame.counts)
    result = []
    for label, detections in totals.most_common():
        peak = max(timeline, key=lambda f: f.counts.get(label, 0))  # the first one, if equal
        result.append(
            ClassComposition(
                label=label,
                detections=detections,
                frames_with_class=sum(label in f.counts for f in timeline),
                mean_per_frame=round(detections / len(timeline), 3),
                peak_count=peak.counts[label],
                peak_evidence=Evidence(
                    frame_index=peak.frame_index, timestamp_ms=peak.timestamp_ms
                ),
            )
        )
    return result


def sightings(
    frames: Sequence[FrameResult], settings: AnalysisSettings
) -> dict[int, list[Sighting]]:
    """All reported boxes of each track, in time order."""
    result: dict[int, list[Sighting]] = {}
    for frame in frames:
        for p in reported(frame, settings):
            if p.track_id is not None:
                result.setdefault(p.track_id, []).append((frame, p))
    return result


def observe(track_id: int, seen: list[Sighting]) -> TrackObservation:
    scores = [p.confidence for _, p in seen]
    labels = Counter(p.label for _, p in seen)
    best = max(seen, key=lambda s: s[1].confidence)[0]
    shown = {f.frame_index: evidence(f) for f in (seen[0][0], best, seen[-1][0])}
    return TrackObservation(
        track_id=track_id,
        label=labels.most_common(1)[0][0],
        frames_by_label=dict(labels.most_common()),
        first_observed_ms=seen[0][0].timestamp_ms,
        last_observed_ms=seen[-1][0].timestamp_ms,
        observed_frames=len(seen),
        confidence_min=min(scores),
        confidence_median=median(scores),
        confidence_max=max(scores),
        image_regions_observed=list(dict.fromkeys(region(p) for _, p in seen)),
        evidence=[shown[index] for index in sorted(shown)],
    )


def region_changes(track_id: int, label: str, seen: list[Sighting]) -> list[RegionChange]:
    return [
        RegionChange(
            track_id=track_id,
            label=label,
            from_region=region(a),
            to_region=region(b),
            evidence=[evidence(before), evidence(after)],
        )
        for (before, a), (after, b) in pairwise(seen)
        if region(a) != region(b)
    ]


def _name(label: str) -> str:
    return label.replace("_", " ")


def _time(ms: float) -> str:
    return f"{ms / 1000:.1f} s"


def summarize(
    cover: Coverage,
    classes: Sequence[ClassComposition],
    tracks: Sequence[TrackObservation],
    settings: AnalysisSettings,
) -> list[Statement]:
    """Fixed sentences filled with the values above."""
    total = cover.processed_frames
    found = total - cover.frames_without_detections
    result = [
        Statement(
            text=f"{total} frames were analyzed between {_time(cover.first_ms)} and "
            f"{_time(cover.last_ms)}. Objects were reported in {found} of them, at confidence "
            f"{settings.report_threshold:g} or higher.",
            evidence=[],
        )
    ]
    if not classes:
        result.append(
            Statement(
                text="No supported object was reported. This does not mean that none was there.",
                evidence=[],
            )
        )
    for c in classes:
        result.append(
            Statement(
                text=f"{_name(c.label).capitalize()}: reported in {c.frames_with_class} of {total} "
                f"frames, {c.mean_per_frame:.2f} per frame on average. The highest count was "
                f"{c.peak_count}, first at {_time(c.peak_evidence.timestamp_ms)}.",
                evidence=[c.peak_evidence],
            )
        )
    if tracks:
        longest = max(tracks, key=lambda t: t.observed_frames)
        result.append(
            Statement(
                text=f"The track with the most observations is {_name(longest.label)} "
                f"#{longest.track_id}: first reported at {_time(longest.first_observed_ms)}, last "
                f"at {_time(longest.last_observed_ms)}, in {longest.observed_frames} frames.",
                evidence=[longest.evidence[0], longest.evidence[-1]],
            )
        )
    for gap in cover.gaps:
        result.append(
            Statement(
                text=f"Nothing was analyzed between {_time(gap.before.timestamp_ms)} and "
                f"{_time(gap.after.timestamp_ms)}. What happened there is unknown.",
                evidence=[gap.before, gap.after],
            )
        )
    return result
