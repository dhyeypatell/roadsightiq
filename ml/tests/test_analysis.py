from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest

from ml.error_analysis import analyze
from ml.metrics import average_precision
from ml.tests.test_metrics import BOX, FAR, prediction, truth
from ml.uncertainty import ResampledAP


def labeled(*boxes: tuple[int, int, list[float]]) -> dict[str, Any]:
    result = truth(*boxes)
    for item in result["annotations"]:
        item.update(occluded=item["id"] == 1, source_category="person")
    return result


def test_each_false_positive_gets_one_cause() -> None:
    reference = labeled((1, 0, BOX), (2, 3, BOX))
    result = analyze(
        reference,
        [
            prediction(1, 0, 0.9, BOX),  # correct
            prediction(1, 0, 0.8, BOX),  # repeated
            prediction(1, 1, 0.7, BOX),  # car reported as truck
            prediction(1, 0, 0.6, [10.0, 10.0, 20.0, 20.0]),  # overlaps the car by 16%
            prediction(2, 0, 0.5, FAR),  # nothing there
            prediction(2, 3, 0.1, BOX),  # below the threshold, so the person counts as missed
        ],
        0.25,
    )
    assert result["false_positive_causes"] == {
        "second box on an object already found": 1,
        "wrong class": 1,
        "poorly placed box": 1,
        "no labeled object there": 1,
    }
    assert result["class_confusions"] == {"car reported as truck": 1}
    assert result["recall_by_size"] == {"medium": {"objects": 2, "recall": 0.5}}
    assert result["recall_by_occlusion"]["occluded"]["recall"] == 1.0


@pytest.mark.skipif(find_spec("pycocotools") is None, reason="ml group not installed")
def test_resampled_score_matches_the_normal_evaluator() -> None:
    reference = truth((1, 0, BOX), (2, 0, BOX), (2, 3, BOX))
    predictions = [prediction(1, 0, 0.9, BOX), prediction(2, 3, 0.8, FAR)]
    sampler = ResampledAP(reference, predictions)
    expected = average_precision(reference, predictions)["map_50_95"]
    assert sampler.score(np.array([0, 1])) == pytest.approx(expected)
    # Drawing only the first image twice leaves one class, found every time.
    assert sampler.score(np.array([0, 0])) == pytest.approx(1.0)
