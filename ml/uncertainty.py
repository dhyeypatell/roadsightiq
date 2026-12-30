"""Bootstrap interval for the mAP@50:95 difference between two saved evaluations.

Usage: uv run python -m ml.uncertainty <report A> <report B> --name <output>
A test set is only a sample of road scenes. Redrawing its images with replacement many times shows
how much the difference (B minus A) could change with a different sample. Both models are scored
on the same redrawn images each time. Differences between training seeds are not covered.
"""

import argparse
import contextlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ml.checkpoints import REPO_ROOT
from ml.evaluate import DATASET
from ml.reports import ensure_writable, write_report

REPORTS = REPO_ROOT / "artifacts" / "evaluations"


class ResampledAP:
    """Matches boxes once, then recomputes mAP quickly for any redrawn list of images."""

    def __init__(self, truth: dict[str, Any], predictions: list[dict[str, Any]]) -> None:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        with contextlib.redirect_stdout(io.StringIO()):
            reference = COCO()
            reference.dataset = truth
            reference.createIndex()
            self.evaluation = COCOeval(reference, reference.loadRes(predictions), "bbox")
            parameters = self.evaluation.params
            parameters.areaRng, parameters.areaRngLbl = [[0, 1e10]], ["all"]
            parameters.maxDets = [100]
            self.evaluation.evaluate()
        # evalImgs is a flat list ordered by class, then image.
        self.images = len(parameters.imgIds)
        cells = np.empty(len(self.evaluation.evalImgs), dtype=object)
        cells[:] = self.evaluation.evalImgs
        self.cells = cells.reshape(len(parameters.catIds), self.images)

    def score(self, picks: np.ndarray[Any, Any]) -> float:
        self.evaluation.evalImgs = self.cells[:, picks].flatten().tolist()
        with contextlib.redirect_stdout(io.StringIO()):
            self.evaluation.accumulate()
        precision = self.evaluation.eval["precision"]
        return float(precision[precision > -1].mean())


def _differences(job: tuple[Any, Any, Any, int, int]) -> list[float]:
    truth, first, second, count, seed = job
    a, b = ResampledAP(truth, first), ResampledAP(truth, second)
    random = np.random.default_rng(seed)
    result = []
    for _ in range(count):
        picks = random.integers(0, a.images, a.images)
        result.append(b.score(picks) - a.score(picks))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--name", required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = REPORTS / f"{Path(args.name).name}.json"
    ensure_writable(output, args.overwrite)

    def load(name: str) -> Any:
        return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))

    a, b = load(args.first), load(args.second)
    if a["ground_truth_sha256"] != b["ground_truth_sha256"]:
        raise SystemExit("the reports use different ground truth")
    truth = json.loads((DATASET / "annotations" / f"{a['split']}.json").read_text("utf-8"))
    first, second = load(f"{args.first}_predictions"), load(f"{args.second}_predictions")
    everything = np.arange(len(truth["images"]))
    observed = [ResampledAP(truth, p).score(everything) for p in (first, second)]
    for value, report in zip(observed, (a, b), strict=True):
        if abs(value - report["average_precision"]["map_50_95"]) > 1e-9:
            raise SystemExit("recomputed mAP does not match the saved report")

    share = -(-args.resamples // args.workers)
    jobs = [(truth, first, second, share, seed) for seed in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        differences = [value for part in pool.map(_differences, jobs) for value in part]
    low, high = np.percentile(differences, [2.5, 97.5])
    result = {
        "first": args.first,
        "second": args.second,
        "split": a["split"],
        "map_50_95": observed,
        "difference": observed[1] - observed[0],
        "interval_95": [float(low), float(high)],
        "resamples": len(differences),
        "share_of_resamples_above_zero": float(np.mean(np.array(differences) > 0)),
    }
    write_report(output, json.dumps(result, indent=2), args.overwrite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
