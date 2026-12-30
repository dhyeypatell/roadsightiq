"""Choose moments where a person should check the model. A candidate is a question, not an error.

The rules are fixed and repeatable. They cannot find everything: an object that no model reported is
never listed, and a confident prediction can still be wrong.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

from backend.app.schemas import (
    AnalysisSettings,
    CandidatePrediction,
    FrameResult,
    Prediction,
    ReviewCandidate,
    ReviewRule,
    TrackedPrediction,
)
from backend.app.services.scene_analytics import evidence
from ml.geometry import Box, iou
from ml.tracking import GROUPS

CHAIN_IOU = 0.3
CHAIN_FRAMES = 2


@dataclass
class Chain:
    """The same finding in neighboring frames, so that one object gives one candidate."""

    items: list[tuple[FrameResult, Prediction]] = field(default_factory=list)


def _box(p: Prediction) -> Box:
    return p.box.x_min, p.box.y_min, p.box.x_max, p.box.y_max


def overlap(a: Prediction, b: Prediction) -> float:
    return iou(_box(a), _box(b))


def compare_places(a: Prediction, b: Prediction) -> tuple[float, float]:
    """Distance between two box centers, in average box sizes, and the ratio of their areas."""
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = _box(a), _box(b)
    aw, ah, bw, bh = ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1
    distance = max(
        abs(ax1 + ax2 - bx1 - bx2) / (aw + bw),
        abs(ay1 + ay2 - by1 - by2) / (ah + bh),
    )
    ratio = aw * ah / (bw * bh)
    return distance, max(ratio, 1 / ratio)


def _track(p: Prediction) -> int | None:
    return p.track_id if isinstance(p, TrackedPrediction) else None


def _same_group(a: Prediction, b: Prediction) -> bool:
    return GROUPS[a.label] == GROUPS[b.label]


def link(found: Sequence[tuple[FrameResult, Prediction]]) -> list[Chain]:
    """Join findings by track ID or, without one, by overlap with a finding just before."""
    chains: list[Chain] = []
    for frame, p in found:
        for chain in chains:
            last_frame, last = chain.items[-1]
            distance = frame.frame_index - last_frame.frame_index
            if distance == 0 or _track(last) != _track(p):
                continue
            if _track(p) is not None or (
                distance <= CHAIN_FRAMES and _same_group(last, p) and overlap(last, p) >= CHAIN_IOU
            ):
                chain.items.append((frame, p))
                break
        else:
            chains.append(Chain([(frame, p)]))
    return chains


def _candidate(
    rule: ReviewRule,
    reason: str,
    items: Sequence[tuple[FrameResult, Prediction, str]],
) -> ReviewCandidate:
    """Build a candidate from (frame, prediction, model ID) entries."""
    frame, first, model_id = items[0]
    number = _track(first)
    name = f"t{number}" if number is not None else f"{model_id}-x{round(first.box.x_min * 1000)}"
    frames = {f.frame_index: evidence(f) for f, _, _ in items}
    return ReviewCandidate(
        candidate_id=f"{rule}-f{frame.frame_index}-{name}-y{round(first.box.y_min * 1000)}",
        rule=rule,
        reason=reason,
        evidence=[frames[index] for index in sorted(frames)],
        predictions=[
            CandidatePrediction(
                frame_index=f.frame_index,
                model_id=source,
                class_id=p.class_id,
                label=p.label,
                confidence=p.confidence,
                box=p.box,
                track_id=_track(p),
            )
            for f, p, source in items
        ],
    )


def _name(p: Prediction) -> str:
    number = _track(p)
    return p.label.replace("_", " ") + (f" #{number}" if number is not None else "")


def low_confidence(
    frames: Sequence[FrameResult], model_id: str, settings: AnalysisSettings
) -> list[ReviewCandidate]:
    """Objects whose typical score is only just high enough to be reported."""
    reported = [
        (f, p) for f in frames for p in f.predictions if p.confidence >= settings.report_threshold
    ]
    result = []
    for chain in link(reported):
        typical = median(p.confidence for _, p in chain.items)
        if typical < settings.low_confidence_below:
            frame, best = max(chain.items, key=lambda item: item[1].confidence)
            count = len(chain.items)
            reason = (
                f"{_name(best).capitalize()} was reported with a typical confidence of only "
                f"{typical:.2f} in {count} frame{'s' if count > 1 else ''}."
            )
            result.append(_candidate("low_confidence", reason, [(frame, best, model_id)]))
    return result


def _tracks(
    frames: Sequence[FrameResult],
) -> dict[int, list[tuple[FrameResult, TrackedPrediction]]]:
    """All boxes of each track, also weak ones: the tracker used them to continue it."""
    tracks: dict[int, list[tuple[FrameResult, TrackedPrediction]]] = {}
    for f in frames:
        for p in f.predictions:
            if p.track_id is not None:
                tracks.setdefault(p.track_id, []).append((f, p))
    return tracks


def short_tracks(
    frames: Sequence[FrameResult], model_id: str, settings: AnalysisSettings
) -> list[ReviewCandidate]:
    """Tracks that vanish at once. Those at the ends of the clip may simply be cut off."""
    result = []
    for seen in _tracks(frames).values():
        cut_off = seen[0][0] is frames[0] or seen[-1][0] is frames[-1]
        if len(seen) <= settings.short_track_frames and not cut_off:
            count = len(seen)
            reason = (
                f"{_name(seen[0][1]).capitalize()} was tracked in only {count} "
                f"frame{'s' if count > 1 else ''}."
            )
            result.append(_candidate("short_track", reason, [(f, p, model_id) for f, p in seen]))
    return result


def broken_tracks(
    frames: Sequence[FrameResult], model_id: str, settings: AnalysisSettings
) -> list[ReviewCandidate]:
    """A track that ends where another begins shortly after: possibly one object with two IDs."""
    tracks = list(_tracks(frames).values())
    pairs = []
    for old in tracks:
        for new in tracks:
            (end, a), (start, b) = old[-1], new[0]
            wait = start.timestamp_ms - end.timestamp_ms
            if 0 < wait <= settings.broken_track_seconds * 1000 and _same_group(a, b):
                distance, ratio = compare_places(a, b)
                if (
                    distance <= settings.broken_track_distance
                    and ratio <= settings.broken_track_size_ratio
                ):
                    pairs.append((distance, old, new))
    result, ended, started = [], set(), set()
    for _, old, new in sorted(pairs, key=lambda pair: pair[0]):
        (end, a), (start, b) = old[-1], new[0]
        if a.track_id in ended or b.track_id in started:
            continue
        ended.add(a.track_id)
        started.add(b.track_id)
        reason = (
            f"{_name(a).capitalize()} was last reported at {end.timestamp_ms / 1000:.1f} s, and "
            f"{_name(b)} started nearby at {start.timestamp_ms / 1000:.1f} s. "
            "They may be one object."
        )
        result.append(
            _candidate("broken_track", reason, [(end, a, model_id), (start, b, model_id)])
        )
    return result


def disagreements(
    frames: Sequence[FrameResult], model_id: str, other_id: str, settings: AnalysisSettings
) -> list[ReviewCandidate]:
    """Compare both models on identical frames, with the same class groups and thresholds."""
    result = []
    main = [(f, list[Prediction](f.predictions)) for f in frames]
    other = [(f, f.comparison or []) for f in frames]
    for source, source_id, against, against_id in (
        (main, model_id, other, other_id),
        (other, other_id, main, model_id),
    ):
        lone = []
        for (f, mine), (_, theirs) in zip(source, against, strict=True):
            for p in mine:
                if p.confidence >= settings.disagreement_confidence and not any(
                    _same_group(p, q)
                    and q.confidence >= settings.report_threshold
                    and overlap(p, q) >= settings.disagreement_iou
                    for q in theirs
                ):
                    lone.append((f, p))
        for chain in link(lone):
            f, best = max(chain.items, key=lambda item: item[1].confidence)
            reason = (
                f"The {source_id} model reported {_name(best)} at {best.confidence:.2f}, but the "
                f"{against_id} model reported no matching object."
            )
            result.append(_candidate("model_disagreement", reason, [(f, best, source_id)]))
    return result


def find(
    frames: Sequence[FrameResult], model_id: str, other_id: str | None, settings: AnalysisSettings
) -> tuple[list[ReviewCandidate], dict[str, int]]:
    """Return the candidates in time order and how many each rule found, before the limit."""
    by_rule: dict[ReviewRule, list[ReviewCandidate]] = {
        "low_confidence": low_confidence(frames, model_id, settings),
        "short_track": short_tracks(frames, model_id, settings),
        "broken_track": broken_tracks(frames, model_id, settings),
    }
    if other_id is not None:
        by_rule["model_disagreement"] = disagreements(frames, model_id, other_id, settings)
    kept = [c for found in by_rule.values() for c in spread(found, settings.max_per_rule)]
    kept.sort(key=lambda c: (c.evidence[0].frame_index, c.candidate_id))
    repeats: Counter[str] = Counter()
    for candidate in kept:  # two findings can start in the same place of the same frame
        repeats[candidate.candidate_id] += 1
        if (number := repeats[candidate.candidate_id]) > 1:
            candidate.candidate_id += f"-{number}"
    return kept, {rule: len(found) for rule, found in by_rule.items()}


def spread(found: list[ReviewCandidate], limit: int) -> list[ReviewCandidate]:
    """Keep at most `limit`, evenly over the clip rather than only its beginning."""
    found = sorted(found, key=lambda c: (c.evidence[0].frame_index, c.candidate_id))
    if len(found) <= limit:
        return found
    return [found[i * len(found) // limit] for i in range(limit)]
