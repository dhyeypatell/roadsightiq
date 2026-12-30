"""Choose ByteTrack settings on development drives, then score them once on separate test drives.

Usage:
  uv run python -m ml.evaluate_tracking --run yolo26n-960-e40            # compare settings on dev
  uv run python -m ml.evaluate_tracking --run yolo26n-960-e40 --final    # one test-drive result

The test compares the settings in tracking.yaml with the library defaults. Run it only
once, because results on the test drives must never be used to choose settings.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from itertools import product
from typing import Any

import numpy as np
import yaml

from ml.argoverse import Label, load_drive, read_rows, sweep_times
from ml.checkpoints import REPO_ROOT, CheckpointSpec, load_run_spec
from ml.evaluate import git_revision
from ml.inference import Detection, detect, load_model, resolve_device
from ml.prepare_argoverse import CONFIG, DATA, MANIFEST
from ml.reports import ensure_writable, write_report
from ml.track_metrics import TrackCounts, Tracked, Truth, score_clip
from ml.tracking import GROUPS, TRACKING_CONFIG, ClipTracker, TrackingConfig, load_tracking_config

FPS = 5.0
LIBRARY_DEFAULTS = TrackingConfig(0.25, 0.1, 0.25, 0.8, 1.5, 1.0)
SCORED_GROUPS = ("vehicle", "person", "two_wheeler")


@dataclass(frozen=True)
class Clip:
    drive: str
    width: int
    height: int
    truth: dict[str, list[list[Truth]]]  # group -> frame -> labels
    detections: list[list[Detection]]
    skipped: int  # labeled moments without a camera picture


def visible_share(label: Label, others: list[Label]) -> float:
    """Share of the full box that is in the picture and not behind the box of a nearer object."""
    x1, y1, x2, y2 = label.box
    xs = np.linspace(x1, x2, 21)[:-1] + (x2 - x1) / 40
    ys = np.linspace(y1, y2, 21)[:-1] + (y2 - y1) / 40
    hidden = np.zeros((20, 20), dtype=bool)
    for other in others:
        if other.depth < label.depth:
            a, b, c, d = other.box
            hidden |= np.outer((ys >= b) & (ys <= d), (xs >= a) & (xs <= c))
    return float((~hidden).mean() * (x2 - x1) * (y2 - y1) / label.full_area)


def to_truth(labels: list[Label], rules: dict[str, Any]) -> dict[str, list[Truth]]:
    result: dict[str, list[Truth]] = {group: [] for group in SCORED_GROUPS}
    for label in labels:
        ignored = (
            label.box[3] - label.box[1] < rules["min_height_px"]
            or label.points < rules["min_lidar_points"]
            or visible_share(label, labels) < rules["min_visible"]
        )
        result[label.group].append(Truth(label.track, label.box, ignored))
    return result


def load_clips(
    drives: list[str], config: dict[str, Any], spec: CheckpointSpec, model: Any, device: str
) -> list[Clip]:
    clips = []
    for drive in drives:
        frames, width, height = load_drive(
            DATA / drive, config["camera"], config["labels_per_frame"]
        )
        rows = read_rows(DATA / drive / "annotations.feather")
        moments = len(sweep_times(rows, config["labels_per_frame"]))
        truth = [to_truth(frame.labels, config["scoring"]) for frame in frames]
        detections = [detect(model, frame.image, spec, device) for frame in frames]
        by_group = {group: [frame[group] for frame in truth] for group in SCORED_GROUPS}
        clips.append(Clip(drive, width, height, by_group, detections, moments - len(frames)))
    return clips


def score(
    clip: Clip, settings: TrackingConfig, match_iou: dict[str, float]
) -> dict[str, TrackCounts]:
    tracker = ClipTracker(settings, FPS, clip.width, clip.height)
    tracks: dict[str, list[list[Tracked]]] = {group: [] for group in SCORED_GROUPS}
    for detections in clip.detections:
        ids = tracker.update(detections)
        for group in SCORED_GROUPS:
            tracks[group].append(
                [
                    Tracked(
                        i,
                        (
                            d.box[0] * clip.width,
                            d.box[1] * clip.height,
                            d.box[2] * clip.width,
                            d.box[3] * clip.height,
                        ),
                    )
                    for d, i in zip(detections, ids, strict=True)
                    if i is not None and GROUPS[d.label] == group
                ]
            )
    return {g: score_clip(clip.truth[g], tracks[g], match_iou[g]) for g in SCORED_GROUPS}


def total(counts: list[dict[str, TrackCounts]]) -> TrackCounts:
    return sum((c for clip in counts for c in clip.values()), TrackCounts())


def evaluate(
    settings: TrackingConfig, clips: list[Clip], match_iou: dict[str, float]
) -> list[dict[str, TrackCounts]]:
    return [score(clip, settings, match_iou) for clip in clips]


def candidates() -> list[TrackingConfig]:
    """Every combination that is compared on the development drives."""
    grid = product(
        (0.25, 0.35, 0.5, 0.6), (0.0, 0.1), (0.8, 0.9, 0.95), (1.0, 1.5, 2.0), (0.7, 1.0)
    )
    return [
        TrackingConfig(high, 0.1, round(high + extra, 2), match, lost, duplicate)
        for high, extra, match, lost, duplicate in grid
    ]


def interval(
    chosen: list[dict[str, TrackCounts]], default: list[dict[str, TrackCounts]], seed: int
) -> dict[str, list[float]]:
    """95% bootstrap intervals from drawing whole drives, because frames of a drive are alike."""
    rng = np.random.default_rng(seed)

    def idf1(counts: list[dict[str, TrackCounts]], picks: Any) -> float:
        return float(total([counts[i] for i in picks]).summary()["idf1"] or 0)

    draws = [rng.integers(0, len(chosen), len(chosen)) for _ in range(2000)]
    first = [idf1(chosen, d) for d in draws]
    second = [idf1(default, d) for d in draws]

    def limits(values: Any) -> list[float]:
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    return {"idf1": limits(first), "idf1_gain": limits(np.subtract(first, second))}


def describe(counts: list[dict[str, TrackCounts]], clips: list[Clip]) -> dict[str, Any]:
    return {
        "all": total(counts).summary(),
        "groups": {g: total([{g: c[g]} for c in counts]).summary() for g in SCORED_GROUPS},
        "drives": {clip.drive: total([c]).summary() for clip, c in zip(clips, counts, strict=True)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="training run under artifacts/finetuned")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--final", action="store_true", help="score the test drives, once")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dev report")
    args = parser.parse_args()
    split = "tracking_test" if args.final else "tracking_dev"
    output = REPO_ROOT / "artifacts" / "evaluations" / f"{split}.json"
    # The test result is never replaced: a second look would make it a development result.
    overwrite = args.overwrite and not args.final
    ensure_writable(output, overwrite)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    drives = json.loads(MANIFEST.read_text(encoding="utf-8"))[split]
    device, hardware = resolve_device(args.device)
    spec = load_run_spec(args.run)
    clips = load_clips(drives, config, spec, load_model(spec), device)
    match_iou = config["scoring"]["match_iou"]
    report: dict[str, Any] = {
        "split": split,
        "model_version": args.run,
        "checkpoint_sha256": spec.sha256,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "hardware": hardware,
        "versions": {n: version(n) for n in ("torch", "ultralytics", "lap")},
        "config": config,
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "tracking_config_sha256": hashlib.sha256(TRACKING_CONFIG.read_bytes()).hexdigest(),
        "drives_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "drives": len(clips),
        "frames": sum(len(c.detections) for c in clips),
        "skipped_frames": {c.drive: c.skipped for c in clips if c.skipped},
    }
    if args.final:
        chosen = load_tracking_config()
        ours = evaluate(chosen, clips, match_iou)
        base = evaluate(LIBRARY_DEFAULTS, clips, match_iou)
        report["chosen"] = {"settings": asdict(chosen), **describe(ours, clips)}
        report["defaults"] = {"settings": asdict(LIBRARY_DEFAULTS), **describe(base, clips)}
        report["interval_95"] = interval(ours, base, config["seed"])
    else:
        options = candidates()
        run_one = partial(evaluate, clips=clips, match_iou=match_iou)
        with ProcessPoolExecutor(6) as pool:
            results = list(pool.map(run_one, options, chunksize=6))
        ranked = sorted(
            zip(options, results, strict=True),
            key=lambda r: (-(total(r[1]).summary()["idf1"] or 0), total(r[1]).switches),
        )
        report["ranking"] = [
            {"settings": asdict(option), **total(counts).summary()} for option, counts in ranked
        ]
        base = evaluate(LIBRARY_DEFAULTS, clips, match_iou)
        report["defaults"] = {"settings": asdict(LIBRARY_DEFAULTS), **describe(base, clips)}
        report["best"] = {"settings": asdict(ranked[0][0]), **describe(ranked[0][1], clips)}
    write_report(output, json.dumps(report, indent=2), overwrite)
    for name in ("defaults", "best", "chosen"):
        if name in report:
            print(name, json.dumps({k: report[name][k] for k in ("settings", "all", "groups")}))
    print("interval", report.get("interval_95"))


if __name__ == "__main__":
    main()
