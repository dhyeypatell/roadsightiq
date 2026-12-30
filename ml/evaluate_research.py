"""Compare camera-only distances and event candidates with LiDAR and labels.

Usage:
  uv run python -m ml.evaluate_research --run yolo26n-960-e40            # development drives
  uv run python -m ml.evaluate_research --run yolo26n-960-e40 --final    # test drives, once

The settings in research.yaml were chosen on the development drives. The test runs only
once, and its result is never replaced. It also writes the recordings for the replay page.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.argoverse import LabeledFrame, load_camera, load_drive, load_lidar
from ml.checkpoints import REPO_ROOT, load_run_spec
from ml.depth import DEPTH_CONFIG, load_depth_model, load_depth_spec, relative_depth
from ml.evaluate import git_revision
from ml.events import Event, Motion, Place, match_events, motion
from ml.geometry import iou
from ml.inference import detect_pixels, load_model, resolve_device
from ml.prepare_argoverse import CONFIG, DATA
from ml.prepare_research import RESEARCH_MANIFEST
from ml.reports import ensure_writable, write_report
from ml.research import (
    FPS,
    RESEARCH_CONFIG,
    FrameEstimate,
    ObjectEstimate,
    ResearchConfig,
    candidate_events,
    load_research_config,
    median,
    predict_drive,
    reference_events,
    reference_places,
    seconds_of,
    usable,
)
from ml.tracking import GROUPS, TRACKING_CONFIG, ClipTracker, load_tracking_config

RECORDINGS = REPO_ROOT / "artifacts" / "research"
METHODS = {"reported": "depth_m", "flat_road": "flat_m", "combined": "combined_m"}
BINS = ((0, 10), (10, 20), (20, 40), (40, 60), (60, 500))


@dataclass
class DriveResult:
    drive: str
    matches: list[dict[str, Any]]  # one row per detection matched to a label
    lidar: list[dict[str, float]]  # one row per picture with a LiDAR sweep
    speeds: list[tuple[float, float]]  # (estimated, reference) closing speed
    events: dict[str, dict[str, Any]]  # method -> counts
    failures: Counter[str]
    detect_ms: list[float]
    depth_ms: list[float]
    skipped_scale: int


def pair_labels(
    objects: list[ObjectEstimate], frame: LabeledFrame, size: tuple[int, int], rules: dict[str, Any]
) -> dict[int, int]:
    """Object index -> label index, best confidence first, each label used once."""
    used: dict[int, int] = {}
    for i in sorted(range(len(objects)), key=lambda i: -objects[i].confidence):
        box, group = objects[i].box, GROUPS[objects[i].label]
        pixels = (box[0] * size[0], box[1] * size[1], box[2] * size[0], box[3] * size[1])
        options = [
            (iou(pixels, label.box), j)
            for j, label in enumerate(frame.labels)
            if label.group == group and j not in used.values()
        ]
        overlap, best = max(options, default=(0.0, -1))
        if overlap >= rules["match_iou"][group]:
            used[i] = best
    return used


def lidar_errors(points: Any, relative: Any, scale: Any, size: tuple[int, int]) -> dict[str, float]:
    """Compare every LiDAR point up to 80 m with the combined depth picture."""
    points = points[points[:, 2] < 80]
    rows, columns = relative.shape
    y = (points[:, 1] / size[1] * rows).astype(int)
    x = (points[:, 0] / size[0] * columns).astype(int)
    depth = 1 / np.maximum(scale[0] * relative[y, x] + scale[1], 1 / 120)
    ratio = np.maximum(depth / points[:, 2], points[:, 2] / depth)
    error = np.abs(depth - points[:, 2]) / points[:, 2]
    return {"abs_rel": float(error.mean()), "within_25": float((ratio < 1.25).mean())}


def why_missed(event: Event, seen: dict[str, list[ObjectEstimate]]) -> str:
    """Explain a missed event from what the camera pipeline had for this object at that time."""
    found = seen.get(event.track, [])
    if len(found) < 3:
        return "object not detected or matched"
    if sum(o.track_id is not None for o in found) < 3:
        return "object not tracked"
    if sum(o.depth_m is not None for o in found) < 3:
        return "distance unavailable"
    return "distances did not meet the rule"


def score_events(
    predicted: list[Event],
    reference: list[Event],
    same: dict[str, set[str]],
    tolerance: float,
) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    pairs = match_events(predicted, reference, same, tolerance)
    found = {j for _, j in pairs}
    extra = [p for i, p in enumerate(predicted) if i not in {a for a, _ in pairs}]
    referenced = {r.track for r in reference}
    return {
        "candidates": len(predicted),
        "reference": len(reference),
        "matched": len(pairs),
        "missed": len(reference) - len(found),
        "false": len(extra),
        # False, but about an object that has a reference event at another time or under another ID.
        "false_same_object": sum(bool(same.get(p.track, set()) & referenced) for p in extra),
        "start_error_s": [
            predicted[i].start.seconds - reference[j].start.seconds for i, j in pairs
        ],
    }, pairs


def evaluate_drive(
    drive: str, models: dict[str, Any], config: dict[str, Any], research: ResearchConfig
) -> tuple[DriveResult, dict[str, Any]]:
    root, rules, scoring = DATA / drive, config["scoring"], research.scoring
    camera = load_camera(root, config["camera"])
    size = (camera.width, camera.height)
    labeled, _, _ = load_drive(root, config["camera"], config["labels_per_frame"])
    seconds = seconds_of(labeled)
    lidar: list[tuple[int, Any]] = []
    folder = RECORDINGS / "scenarios" / drive

    def keep(index: int, pixels: Any, relative: Any) -> None:
        points = load_lidar(root, camera, labeled[index])
        if len(points):
            lidar.append((index, (points, relative)))
        save_preview(folder, index, pixels)

    frames = predict_drive(
        [f.image for f in labeled],
        seconds,
        camera,
        research.estimate,
        ClipTracker(load_tracking_config(), FPS, *size),
        models["detect"],
        models["depth"],
        keep,
    )
    # From here on, labels and LiDAR are used, but only to judge the finished predictions.
    matches: list[dict[str, Any]] = []
    same: dict[str, set[str]] = {}
    seen: dict[str, list[tuple[int, ObjectEstimate]]] = {}
    for index, (estimate, truth) in enumerate(zip(frames, labeled, strict=True)):
        for i, j in pair_labels(estimate.objects, truth, size, rules).items():
            found, label = estimate.objects[i], truth.labels[j]
            seen.setdefault(label.track, []).append((index, found))
            if found.track_id is not None:
                same.setdefault(str(found.track_id), set()).add(label.track)
            if found.confidence >= scoring["min_confidence"] and usable(label, rules):
                row = {name: getattr(found, field) for name, field in METHODS.items()}
                row |= {"frame": index, "group": label.group, "reference": label.near}
                matches.append(row | {"relative": found.relative, "reason": found.reason})
    places = reference_places(labeled, seconds, rules)
    reference = reference_events(places, research.reference_rule)
    tolerance = scoring["tolerance_seconds"]
    events, predicted, pairs = {}, [], []
    for name, field in METHODS.items():
        found_events = candidate_events(frames, research.candidate_rule, field)
        events[name], matched = score_events(found_events, reference, same, tolerance)
        if name == "reported":
            predicted, pairs = found_events, matched
    failures: Counter[str] = Counter()
    missed = {}
    for j, event in enumerate(reference):
        if j not in {b for _, b in pairs}:
            during = [
                o
                for index, o in seen.get(event.track, [])
                if event.start.frame - 5 <= index <= event.end.frame
            ]
            missed[j] = why_missed(event, {event.track: during})
            failures[missed[j]] += 1
    result = DriveResult(
        drive,
        matches,
        [
            lidar_errors(points, relative, scale, size)
            for index, (points, relative) in lidar
            if (scale := frames[index].scale)
        ],
        compare_speeds(frames, places, same, research),
        events,
        failures,
        [f.detect_ms for f in frames],
        [f.depth_ms for f in frames],
        sum(f.scale is None for f in frames),
    )
    record = recording(drive, frames, predicted, reference, pairs, missed, labeled, size)
    return result, record


def compare_speeds(
    frames: list[FrameEstimate],
    places: dict[str, list[Place]],
    same: dict[str, set[str]],
    research: ResearchConfig,
) -> list[tuple[float, float]]:
    """Closing speeds of the same object in the same frame, within the distance of the rule."""
    truth: dict[tuple[str, int], Motion] = {
        (track, m.frame): m
        for track, seen in places.items()
        for m in motion(seen, research.reference_rule)
    }
    tracks: dict[int, list[Place]] = {}
    for index, frame in enumerate(frames):
        for o in frame.objects:
            if o.track_id is not None and o.depth_m is not None:
                place = Place(index, frame.seconds, o.depth_m, o.side * o.depth_m)
                tracks.setdefault(o.track_id, []).append(place)
    result = []
    for track, seen in tracks.items():
        labels = same.get(str(track), set())
        if len(labels) != 1:
            continue  # the ID moved between objects, so there is no single true speed
        for m in motion(seen, research.candidate_rule):
            real = truth.get((next(iter(labels)), m.frame))
            if real and real.depth <= research.reference_rule.max_depth_m:
                result.append((m.closing_mps, real.closing_mps))
    return result


def save_preview(folder: Path, index: int, pixels: Any) -> None:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    height = round(pixels.shape[0] * 720 / pixels.shape[1])
    small = cv2.resize(pixels, (720, height), interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not done:
        raise ValueError("Could not write a preview")
    (folder / f"{index:04d}.jpg").write_bytes(data.tobytes())


def recording(
    drive: str,
    frames: list[FrameEstimate],
    predicted: list[Event],
    reference: list[Event],
    pairs: list[tuple[int, int]],
    missed: dict[int, str],
    labeled: list[LabeledFrame],
    size: tuple[int, int],
) -> dict[str, Any]:
    """Everything the replay page shows. Predictions and reference are kept in separate parts."""

    def number(value: float | None) -> float | None:
        return None if value is None else round(value, 2)

    def event(e: Event) -> dict[str, Any]:
        moments = {"start": e.start, "end": e.end}
        return {"track": e.track, "frames": list(e.frames)} | {
            name: {
                "frame": m.frame,
                "seconds": round(m.seconds, 3),
                "depth_m": number(m.depth),
                "closing_mps": number(m.closing_mps),
            }
            for name, m in moments.items()
        }

    labels_of = {e.track for e in reference}
    boxes: dict[str, list[dict[str, Any]]] = {track: [] for track in sorted(labels_of)}
    groups = {}
    for index, frame in enumerate(labeled):
        for label in frame.labels:
            if label.track in labels_of:
                groups[label.track] = label.group
                x1, y1, x2, y2 = label.box
                box = [x1 / size[0], y1 / size[1], x2 / size[0], y2 / size[1]]
                boxes[label.track].append(
                    {
                        "frame": index,
                        "box": [round(v, 5) for v in box],
                        "depth_m": number(label.near),
                    }
                )
    classes = {
        str(o.track_id): o.label for f in frames for o in f.objects if o.track_id is not None
    }
    return {
        "scenario_id": drive,
        "width": size[0],
        "height": size[1],
        "prediction": {
            "frames": [
                {
                    "seconds": round(f.seconds, 3),
                    "objects": [
                        {
                            "track_id": o.track_id,
                            "label": o.label,
                            "confidence": round(o.confidence, 3),
                            "box": [round(v, 5) for v in o.box],
                            "depth_m": number(o.depth_m),
                            "reason": o.reason,
                        }
                        for o in f.objects
                        if o.confidence >= 0.25
                    ],
                }
                for f in frames
            ],
            "events": [event(e) | {"label": classes[e.track]} for e in predicted],
        },
        "reference": {
            "events": [event(e) | {"group": groups[e.track]} for e in reference],
            "boxes": boxes,
        },
        "comparison": {
            "matched": [[i, j] for i, j in sorted(pairs)],
            "missed": {str(j): reason for j, reason in missed.items()},
        },
    }


def depth_summary(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    values = [(r[method], r["reference"]) for r in rows if r[method] is not None]
    if not values:
        return {"objects": len(rows), "coverage": 0.0 if rows else None}
    estimate, truth = np.array(values).T
    error = np.abs(estimate - truth)
    return {
        "objects": len(rows),
        "coverage": len(values) / len(rows),
        "median_abs_rel": float(np.median(error / truth)),
        "mean_abs_rel": float(np.mean(error / truth)),
        "mean_abs_error_m": float(error.mean()),
        "median_ratio": float(np.median(estimate / truth)),
    }


def order_accuracy(results: list[DriveResult], method: str, ratio: float) -> dict[str, Any]:
    """Share of object pairs in one picture whose nearer object was picked correctly."""
    right = total = 0
    for result in results:
        by_frame: dict[int, list[dict[str, Any]]] = {}
        for row in result.matches:
            if row[method] is not None:
                by_frame.setdefault(row["frame"], []).append(row)
        for rows in by_frame.values():
            for a in range(len(rows)):
                for b in range(a):
                    p, q = rows[a], rows[b]
                    near, far = sorted((p["reference"], q["reference"]))
                    if near <= 0 or far / near < ratio:
                        continue
                    # The depth model gives larger values to nearer things; meters do the opposite.
                    first_nearer = (p[method] > q[method]) == (method == "relative")
                    right += first_nearer == (p["reference"] < q["reference"])
                    total += 1
    return {"pairs": total, "accuracy": right / total if total else None}


def event_summary(results: list[DriveResult], method: str) -> dict[str, Any]:
    counts = [r.events[method] for r in results]
    names = ("candidates", "reference", "matched", "missed", "false", "false_same_object")
    total: dict[str, Any] = {k: sum(c[k] for c in counts) for k in names}
    errors = [e for c in counts for e in c["start_error_s"]]
    quiet = [c for c in counts if c["reference"] == 0]
    return total | {
        "precision": total["matched"] / total["candidates"] if total["candidates"] else None,
        "recall": total["matched"] / total["reference"] if total["reference"] else None,
        "start_error_median_s": median(errors),
        "start_error_abs_median_s": median([abs(e) for e in errors]),
        "drives_without_reference": len(quiet),
        "drives_without_reference_but_with_candidates": sum(c["candidates"] > 0 for c in quiet),
    }


def intervals(results: list[DriveResult], seed: int) -> dict[str, list[float]]:
    """95% bootstrap intervals from drawing whole drives, because events of a drive are alike."""
    rng = np.random.default_rng(seed)
    table = np.array(
        [
            [r.events["reported"][k] for k in ("matched", "candidates", "reference")]
            for r in results
        ],
        dtype=float,
    )
    draws = table[rng.integers(0, len(table), (5000, len(table)))].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = {"precision": draws[:, 0] / draws[:, 1], "recall": draws[:, 0] / draws[:, 2]}
    return {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in shares.items()}


def summarize(results: list[DriveResult], research: ResearchConfig) -> dict[str, Any]:
    rows = [row for r in results for row in r.matches]
    ratio = research.scoring["min_order_ratio"]
    speeds = np.array([s for r in results for s in r.speeds]).reshape(-1, 2)
    lidar = [x for r in results for x in r.lidar]
    failures: Counter[str] = sum((r.failures for r in results), Counter())
    return {
        "distance": {
            method: {"all": depth_summary(rows, method)}
            | {
                f"{a}-{b} m": depth_summary([r for r in rows if a <= r["reference"] < b], method)
                for a, b in BINS
            }
            | {
                group: depth_summary([r for r in rows if r["group"] == group], method)
                for group in ("vehicle", "person", "two_wheeler")
            }
            for method in METHODS
        },
        "unavailable": dict(Counter(r["reason"] for r in rows if r["reason"])),
        "order": {m: order_accuracy(results, m, ratio) for m in ("relative", *METHODS)},
        "lidar": {
            "pictures": len(lidar),
            "abs_rel": float(np.mean([x["abs_rel"] for x in lidar])) if lidar else None,
            "within_25": float(np.mean([x["within_25"] for x in lidar])) if lidar else None,
        },
        "closing_speed": {
            "samples": len(speeds),
            "median_abs_error_mps": median(np.abs(speeds[:, 0] - speeds[:, 1]).tolist()),
        },
        "events": {m: event_summary(results, m) for m in METHODS},
        "missed_because": dict(failures.most_common()),
        "pictures_without_scale": sum(r.skipped_scale for r in results),
        "median_ms": {
            "detection": median([v for r in results for v in r.detect_ms]),
            "depth": median([v for r in results for v in r.depth_ms]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="training run under artifacts/finetuned")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--final", action="store_true", help="score the test drives, once")
    parser.add_argument("--overwrite", action="store_true", help="replace a development report")
    args = parser.parse_args()
    split = "test" if args.final else "dev"
    output = REPO_ROOT / "artifacts" / "evaluations" / f"research_{split}.json"
    # The test result is never replaced: a second look would make it a development result.
    overwrite = args.overwrite and not args.final
    ensure_writable(output, overwrite)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    research = load_research_config()
    drives = json.loads(RESEARCH_MANIFEST.read_text(encoding="utf-8"))[split]
    device, hardware = resolve_device(args.device)
    spec, depth_spec = load_run_spec(args.run), load_depth_spec()
    detector, depth_model = load_model(spec), load_depth_model(depth_spec, device)
    models = {
        "detect": lambda pixels: detect_pixels(detector, pixels, spec, device),
        "depth": lambda pixels: relative_depth(depth_model, pixels, depth_spec, device),
    }
    provenance = {
        "split": split,
        "detector": args.run,
        "detector_sha256": spec.sha256,
        "depth_model": depth_spec.model_version,
        "depth_sha256": depth_spec.sha256,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "hardware": hardware,
        "versions": {n: version(n) for n in ("torch", "ultralytics", "transformers")},
        "config": research.raw,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (RESEARCH_CONFIG, DEPTH_CONFIG, TRACKING_CONFIG, CONFIG, RESEARCH_MANIFEST)
        },
    }
    results = []
    for number, drive in enumerate(drives, 1):
        result, record = evaluate_drive(drive, models, config, research)
        results.append(result)
        record |= {"split": split, "provenance": provenance}
        folder = RECORDINGS / "scenarios" / drive
        (folder / "scenario.json").write_text(json.dumps(record), encoding="utf-8")
        print(f"{number}/{len(drives)} {drive[:8]} frames {len(result.detect_ms)}", flush=True)
    report = {
        **provenance,
        "drives": len(results),
        "frames": sum(len(r.detect_ms) for r in results),
        **summarize(results, research),
        "interval_95": intervals(results, research.raw["seed"]),
        "per_drive": {
            r.drive: {k: v for k, v in r.events["reported"].items() if k != "start_error_s"}
            for r in results
        },
        "candidate_rule": asdict(research.candidate_rule),
    }
    write_report(output, json.dumps(report, indent=2), overwrite)
    shown = ("distance", "unavailable", "order", "lidar", "closing_speed", "events")
    print(
        json.dumps({k: report[k] for k in (*shown, "missed_because", "interval_95", "median_ms")})
    )


if __name__ == "__main__":
    main()
