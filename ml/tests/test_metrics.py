from importlib.util import find_spec
from typing import Any

import pytest

from ml.metrics import average_precision, confidence_sweep, match_counts, precision_recall


def truth(*boxes: tuple[int, int, list[float]]) -> dict[str, Any]:
    return {
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": i} for i in range(7)],
        "annotations": [
            {
                "id": n,
                "image_id": image,
                "category_id": category,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }
            for n, (image, category, bbox) in enumerate(boxes, start=1)
        ],
    }


def prediction(image: int, category: int, score: float, bbox: list[float]) -> dict[str, Any]:
    return {"image_id": image, "category_id": category, "score": score, "bbox": bbox}


BOX = [10.0, 10.0, 50.0, 50.0]
FAR = [300.0, 300.0, 50.0, 50.0]


def test_duplicate_box_is_a_false_positive() -> None:
    target = (0.0, 0.0, 10.0, 10.0)
    assert match_counts([(0.9, target), (0.8, target)], [target]) == (1, 1, 0)
    assert match_counts([], [target]) == (0, 0, 1)


def test_precision_recall_hand_calculated() -> None:
    result = precision_recall(
        truth((1, 0, BOX), (2, 0, BOX)),
        [
            prediction(1, 0, 0.9, BOX),  # correct
            prediction(1, 3, 0.9, BOX),  # right place, wrong class
            prediction(2, 0, 0.1, BOX),  # below the threshold
        ],
        0.25,
    )
    assert (result["car"]["precision"], result["car"]["recall"]) == (1.0, 0.5)
    assert (result["person"]["precision"], result["person"]["recall"]) == (0.0, None)
    assert result["all"]["precision"] == 0.5


def test_confidence_sweep_hand_calculated() -> None:
    rows = confidence_sweep(
        truth((1, 0, BOX), (2, 0, BOX)),
        [prediction(1, 0, 0.9, BOX), prediction(2, 0, 0.3, BOX), prediction(2, 0, 0.12, FAR)],
    )
    by_confidence = {row["confidence"]: row for row in rows}
    assert by_confidence[0.1]["f1"] == pytest.approx(0.8)  # precision 2/3, recall 1
    assert by_confidence[0.2]["f1"] == 1.0
    assert by_confidence[0.5]["f1"] == pytest.approx(2 / 3)  # precision 1, recall 1/2


@pytest.mark.skipif(find_spec("pycocotools") is None, reason="ml group not installed")
def test_average_precision_on_known_cases() -> None:
    reference = truth((1, 0, BOX), (2, 3, BOX))
    perfect = [prediction(1, 0, 0.9, BOX), prediction(2, 3, 0.9, BOX)]
    result = average_precision(reference, perfect)
    assert result["map_50_95"] == pytest.approx(1.0)
    assert result["per_class"]["bus"]["ap_50_95"] is None  # no true boxes: unavailable, not zero

    half = average_precision(reference, [perfect[0], prediction(2, 3, 0.9, FAR)])
    assert half["map_50"] == pytest.approx(0.5)
    assert average_precision(reference, perfect, [1])["per_class"]["person"]["boxes"] == 0


def test_no_predictions_scores_zero_not_null() -> None:
    result = average_precision(truth((1, 0, BOX)), [])
    assert result["map_50_95"] == 0
    assert result["per_class"]["car"]["ap_50"] == 0
    assert result["per_class"]["bus"]["ap_50"] is None
