"""Check on labeled development drives how often a review candidate points to a real problem.

Usage: uv run python -m scripts.check_review_rules --run yolo26n-960-e40

Used to choose the cutoffs in `AnalysisSettings`. Traffic lights are left out, because Argoverse 2
does not label them. The test drives are never read.
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import yaml

from backend.app.schemas import (
    AnalysisSettings,
    BoundingBox,
    CandidatePrediction,
    FrameResult,
    Prediction,
    ReviewCandidate,
    TrackedPrediction,
)
from backend.app.services import review_candidates as rules
from ml.checkpoints import REPO_ROOT, load_run_spec, load_spec
from ml.evaluate_tracking import FPS, Clip, load_clips
from ml.geometry import iou
from ml.inference import Detection, load_model, resolve_device
from ml.prepare_argoverse import CONFIG, MANIFEST
from ml.reports import write_report
from ml.track_metrics import Truth
from ml.tracking import GROUPS, ClipTracker, load_tracking_config


def to_prediction(d: Detection) -> Prediction:
    box = BoundingBox(x_min=d.box[0], y_min=d.box[1], x_max=d.box[2], y_max=d.box[3])
    return Prediction(class_id=d.class_id, label=d.label, confidence=d.confidence, box=box)


def to_frames(clip: Clip, other: Clip) -> list[FrameResult]:
    """The same records that the API stores, without traffic lights."""
    tracker = ClipTracker(load_tracking_config(), FPS, clip.width, clip.height)
    frames = []
    for index, (found, second) in enumerate(zip(clip.detections, other.detections, strict=True)):
        ids = tracker.update(found)
        frames.append(
            FrameResult(
                frame_index=index,
                timestamp_ms=index * 1000 / FPS,
                width=clip.width,
                height=clip.height,
                predictions=[
                    TrackedPrediction(**dict(to_prediction(d)), track_id=i)
                    for d, i in zip(found, ids, strict=True)
                    if d.label != "traffic_light"
                ],
                inference_ms=0,
                comparison=[to_prediction(d) for d in second if d.label != "traffic_light"],
            )
        )
    return frames


def match(clip: Clip, p: CandidatePrediction, overlaps: dict[str, float]) -> Truth | None:
    """The labeled object that this prediction fits, if any."""
    group = GROUPS[p.label]
    box = (
        p.box.x_min * clip.width,
        p.box.y_min * clip.height,
        p.box.x_max * clip.width,
        p.box.y_max * clip.height,
    )
    labels = clip.truth[group][p.frame_index]
    best = max(labels, key=lambda t: iou(t.box, box), default=None)
    return best if best and iou(best.box, box) >= overlaps[group] else None


def verdict(clip: Clip, candidate: ReviewCandidate, overlaps: dict[str, float]) -> str:
    found = [match(clip, p, overlaps) for p in candidate.predictions]
    # Tracks often break at hidden objects. Those labels are ignored in scoring, but useful here.
    if candidate.rule != "broken_track" and any(t is not None and t.ignored for t in found):
        return "unclear"
    if candidate.rule == "broken_track":
        first, second = found
        if first is None or second is None:
            return "unclear"
        return "problem" if first.track == second.track else "fine"
    if candidate.rule == "model_disagreement":  # which model was right?
        return "other model missed it" if found[0] else "false detection"
    return "fine" if all(found) else "problem"


def tally(
    clips: list[Clip],
    frames: list[list[FrameResult]],
    settings: AnalysisSettings,
    overlaps: dict[str, float],
) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = {}
    for clip, records in zip(clips, frames, strict=True):
        for c in rules.find(records, "finetuned", "baseline", settings)[0]:
            name = c.rule
            if name == "model_disagreement":
                result.setdefault(f"{name} ({c.predictions[0].model_id} only)", Counter())[
                    verdict(clip, c, overlaps)
                ] += 1
            else:
                result.setdefault(name, Counter())[verdict(clip, c, overlaps)] += 1
    return {name: dict(counts.most_common()) for name, counts in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    drives = json.loads(MANIFEST.read_text(encoding="utf-8"))["tracking_dev"]
    device, _ = resolve_device(args.device)
    spec = load_run_spec(args.run)
    baseline = replace(load_spec(), image_size=spec.image_size)
    clips = load_clips(drives, config, spec, load_model(spec), device)
    others = load_clips(drives, config, baseline, load_model(baseline), device)
    frames = [to_frames(a, b) for a, b in zip(clips, others, strict=True)]
    overlaps = config["scoring"]["match_iou"]
    unlimited = AnalysisSettings(max_per_rule=100_000)
    # A cutoff of 2 flags every object, which shows how often any reported object is wrong.
    variants: dict[str, dict[str, Any]] = {
        "current": {},
        **{f"low_confidence_below={v}": {"low_confidence_below": v} for v in (0.3, 0.4, 0.5, 2)},
        **{f"short_track_frames={v}": {"short_track_frames": v} for v in (1, 3, 1000)},
        **{f"broken_track_distance={v}": {"broken_track_distance": v} for v in (0.5, 1.5)},
        **{f"broken_track_seconds={v}": {"broken_track_seconds": v} for v in (1.0, 3.0)},
        **{f"disagreement_confidence={v}": {"disagreement_confidence": v} for v in (0.4, 0.5)},
    }
    report = {}
    for name, change in variants.items():
        report[name] = tally(clips, frames, unlimited.model_copy(update=change), overlaps)
        rule = name.split("=")[0]
        for key, counts in report[name].items():
            if name == "current" or rule[:9] == key[:9]:
                print(f"{name:32} {key:36} {sum(counts.values()):5} {counts}")
    write_report(
        REPO_ROOT / "artifacts" / "evaluations" / "review_rules_dev.json",
        json.dumps(
            {
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
                "drives": len(drives),
                "settings": AnalysisSettings().model_dump(),
                "variants": report,
            },
            indent=2,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    main()
