import pytest

from ml.geometry import Box, iou


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 2, 2), (0, 0, 2, 2), 1.0),  # identical
        ((0, 0, 1, 1), (2, 2, 3, 3), 0.0),  # disjoint
        ((0, 0, 1, 1), (1, 0, 2, 1), 0.0),  # touching edges share no area
        ((0, 0, 2, 2), (1, 1, 3, 3), 1 / 7),  # overlap 1, union 4 + 4 - 1
        ((0, 0, 4, 4), (1, 1, 3, 3), 4 / 16),  # contained
    ],
)
def test_iou_hand_calculated(a: Box, b: Box, expected: float) -> None:
    assert iou(a, b) == pytest.approx(expected)
    assert iou(b, a) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [(1, 0, 1, 2), (2, 0, 1, 2), (0, 0, float("nan"), 1)])
def test_invalid_boxes_are_rejected(bad: Box) -> None:
    with pytest.raises(ValueError):
        iou(bad, (0, 0, 1, 1))
