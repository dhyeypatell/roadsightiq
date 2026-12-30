"""Estimate how far away detected objects are, using only the picture and the camera's position.

Two methods, both returning camera-axis depth in meters or None:
  flat_road  the bottom of a box touches the road, and the road is flat
  combined   the depth model, turned into meters by comparing it with the flat road in front
(The depth model alone gives only an order: nearer or farther.)

Nothing in this file reads labels or LiDAR data.
"""

from typing import Any

import numpy as np

from ml.argoverse import Camera
from ml.geometry import Box


def road_depth(camera: Camera, x: Any, y: Any, ground_z: float) -> Any:
    """Depth at which the ray through each pixel meets a flat road; NaN at or above the horizon."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(camera.matrix).T
    down = rays @ camera.mount[2, :3]  # change of height per meter of depth
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (ground_z - camera.mount[2, 3]) / down
    return np.where(down < 0, depth, np.nan)


def flat_road(camera: Camera, box: Box, ground_z: float) -> float | None:
    """Depth of the point where the object stands, or None if that point is not visible."""
    if box[3] > 0.995:
        return None  # cut off by the edge of the picture
    x = (box[0] + box[2]) / 2 * camera.width
    depth = float(road_depth(camera, x, box[3] * camera.height, ground_z))
    return depth if np.isfinite(depth) else None


def road_samples(
    camera: Camera, relative: Any, boxes: list[Box], ground_z: float, reach: tuple[float, float]
) -> tuple[Any, Any]:
    """Relative depth and flat-road depth on the road ahead, leaving out detected objects."""
    rows, columns = relative.shape
    v, u = np.mgrid[0:rows, 0:columns]
    x, y = (u + 0.5) / columns, (v + 0.5) / rows
    depth = road_depth(camera, x * camera.width, y * camera.height, ground_z)
    side = (x * camera.width - camera.matrix[0, 2]) / camera.matrix[0, 0] * depth
    with np.errstate(invalid="ignore"):
        use = (depth > reach[0]) & (depth < reach[1]) & (np.abs(side) < 1.5)
    for box in boxes:
        use &= ~((x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3]))
    return relative[use], depth[use]


def fit_scale(relative: Any, depth: Any, min_samples: int = 200) -> tuple[float, float] | None:
    """Find a, b so that 1 / depth = a * relative + b on the road. None if the road is not usable.

    Points far from the line are given less weight step by step, because the lane ahead can hold
    things that were not detected.
    """
    if len(relative) < min_samples:
        return None
    # Every distance should count equally, but most road pixels are near. Weight by depth squared.
    target, weight = 1 / depth, depth
    design = np.column_stack([relative, np.ones_like(relative)])
    trust = np.ones_like(target)
    for _ in range(10):
        w = (weight * trust)[:, None]
        solution = np.linalg.lstsq(design * w, target * w[:, 0], rcond=None)[0]
        error = np.abs(design @ solution - target) * depth  # relative to the true value
        trust = np.sqrt(1 / np.maximum(1, error / 0.1))
    return (float(solution[0]), float(solution[1])) if solution[0] > 0 else None


def box_relative(relative: Any, box: Box) -> float:
    """Median of the middle of a box, where background is least likely."""
    rows, columns = relative.shape
    width, height = box[2] - box[0], box[3] - box[1]
    left, right = (box[0] + width * 0.25) * columns, (box[2] - width * 0.25) * columns
    top, bottom = (box[1] + height * 0.3) * rows, (box[3] - height * 0.2) * rows
    a, c = min(int(left), columns - 1), min(int(top), rows - 1)
    return float(np.median(relative[c : max(c + 1, int(bottom)), a : max(a + 1, int(right))]))


def to_meters(relative: float, scale: tuple[float, float] | None) -> float | None:
    if scale is None:
        return None
    inverse = scale[0] * relative + scale[1]
    return 1 / inverse if inverse > 1e-3 else None
