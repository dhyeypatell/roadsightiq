"""Tracking scores: identity F1 (IDF1), ID switches, and missed and false boxes.

IDF1 pairs every true object with at most one predicted ID over the whole clip and asks what share
of the boxes agree. An ID switch is counted when a true object gets another ID than last time.
"""

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from ml.geometry import Box, iou


@dataclass(frozen=True)
class Truth:
    track: Hashable
    box: Box
    ignored: bool = False


@dataclass(frozen=True)
class Tracked:
    track: Hashable
    box: Box


@dataclass(frozen=True)
class TrackCounts:
    truth: int = 0  # scored true boxes
    predicted: int = 0  # predicted boxes that remain after ignoring
    identity_matches: int = 0
    matches: int = 0
    switches: int = 0
    objects: int = 0  # true tracks

    def __add__(self, other: "TrackCounts") -> "TrackCounts":
        return TrackCounts(
            *(getattr(self, f.name) + getattr(other, f.name) for f in fields(TrackCounts))
        )

    def summary(self) -> dict[str, float | int | None]:
        def ratio(a: int, b: int) -> float | None:
            return a / b if b else None

        missed, false = self.truth - self.matches, self.predicted - self.matches
        return {
            "idf1": ratio(2 * self.identity_matches, self.truth + self.predicted),
            "id_precision": ratio(self.identity_matches, self.predicted),
            "id_recall": ratio(self.identity_matches, self.truth),
            "id_switches": self.switches,
            "mota": None if not self.truth else 1 - (missed + false + self.switches) / self.truth,
            "detection_recall": ratio(self.matches, self.truth),
            "detection_precision": ratio(self.matches, self.predicted),
            "true_boxes": self.truth,
            "predicted_boxes": self.predicted,
            "true_objects": self.objects,
        }


def assign(gain: Any) -> list[tuple[int, int]]:
    """One-to-one pairs with the largest total gain. Pairs without gain are left out."""
    if not gain.size or not gain.any():
        return []
    import lap

    _, columns, _ = lap.lapjv(gain.max() - gain, extend_cost=True)
    return [(r, int(c)) for r, c in enumerate(columns) if c >= 0 and gain[r, c] > 0]


def _inside(box: Box, region: Box) -> float:
    """Share of `box` that lies within `region`."""
    width = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    height = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    return width * height / ((box[2] - box[0]) * (box[3] - box[1]))


def score_clip(
    truth: Sequence[Sequence[Truth]], predicted: Sequence[Sequence[Tracked]], match_iou: float
) -> TrackCounts:
    """Score one clip, given the true and predicted boxes of each frame."""
    together: Counter[tuple[Hashable, Hashable]] = Counter()
    last: dict[Hashable, Hashable] = {}
    n_truth = n_predicted = matches = switches = 0
    for labels, found in zip(truth, predicted, strict=True):
        overlap = np.array([[iou(t.box, p.box) for p in found] for t in labels])
        overlap = overlap.reshape(len(labels), len(found))
        gain = np.where(overlap >= match_iou, overlap, 0.0)
        # A prediction that fits an ignored label is neither right nor wrong.
        dropped = {p for t, p in assign(gain) if labels[t].ignored}
        paired = {p for _, p in assign(gain)}
        ignored = [t.box for t in labels if t.ignored]
        dropped |= {
            i
            for i, p in enumerate(found)
            if i not in paired and any(_inside(p.box, box) >= 0.5 for box in ignored)
        }
        rows = [i for i, t in enumerate(labels) if not t.ignored]
        columns = [i for i in range(len(found)) if i not in dropped]
        gain = gain[np.ix_(rows, columns)]
        kept = [labels[i] for i in rows]
        left = [found[i] for i in columns]
        n_truth += len(kept)
        n_predicted += len(left)
        for r, c in zip(*np.nonzero(gain), strict=True):
            together[kept[r].track, left[c].track] += 1
        # Prefer the pair of the previous frame, so that near-ties do not look like switches.
        bonus = np.array([[last.get(t.track) == p.track for p in left] for t in kept], dtype=float)
        for r, c in assign(gain + 1000 * bonus.reshape(gain.shape) * (gain > 0)):
            matches += 1
            switches += last.get(kept[r].track, left[c].track) != left[c].track
            last[kept[r].track] = left[c].track

    names = {t.track for frame in truth for t in frame if not t.ignored}
    true_ids = list(dict.fromkeys(t for t, _ in together))
    found_ids = list(dict.fromkeys(p for _, p in together))
    table = np.zeros((len(true_ids), len(found_ids)))
    for (t, p), count in together.items():
        table[true_ids.index(t), found_ids.index(p)] = count
    identity = int(sum(table[r, c] for r, c in assign(table)))
    return TrackCounts(n_truth, n_predicted, identity, matches, switches, len(names))
