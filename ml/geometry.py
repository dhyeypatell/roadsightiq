"""Bounding-box geometry. Boxes are (x_min, y_min, x_max, y_max), in pixels or normalized."""

import math

type Box = tuple[float, float, float, float]


def box_area(box: Box) -> float:
    """Return the area, rejecting non-finite or zero/negative-size boxes."""
    x_min, y_min, x_max, y_max = box
    if not all(math.isfinite(value) for value in box):
        raise ValueError(f"Box has non-finite coordinates: {box}")
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"Box must have min < max on both axes: {box}")
    return (x_max - x_min) * (y_max - y_min)


def iou(a: Box, b: Box) -> float:
    """Intersection over union: shared area / combined area. 0 is disjoint, 1 is identical."""
    area_a, area_b = box_area(a), box_area(b)
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    # Subtract the intersection once because both areas already include it.
    return intersection / (area_a + area_b - intersection)
