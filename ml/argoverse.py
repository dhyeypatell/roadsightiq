"""Read Argoverse 2 drives and turn their 3D labels into 2D boxes on the front camera picture.

A label is a 3D box in the car's own coordinates at the time of a LiDAR sweep. The picture is taken
a few milliseconds later, so each box goes: car at sweep time -> city -> car at picture time ->
camera -> pixels.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml.tracking import GROUPS

NEAR = 0.1  # meters; parts of a box behind the camera are cut off here
MAX_OFFSET_NS = 30_000_000  # the camera runs at 20 Hz, so a picture is at most 25 ms from a sweep

# Argoverse category -> the group in which IDs are tracked. Other names are not our classes.
CATEGORY_GROUP = {
    **dict.fromkeys(
        (
            "REGULAR_VEHICLE",
            "LARGE_VEHICLE",
            "BUS",
            "BOX_TRUCK",
            "TRUCK",
            "TRUCK_CAB",
            "SCHOOL_BUS",
            "ARTICULATED_BUS",
        ),
        GROUPS["car"],
    ),
    **dict.fromkeys(
        ("PEDESTRIAN", "BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER", "OFFICIAL_SIGNALER"),
        GROUPS["person"],
    ),
    **dict.fromkeys(("BICYCLE", "MOTORCYCLE"), GROUPS["bicycle"]),
}

_CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


@dataclass(frozen=True)
class Label:
    track: str
    group: str
    box: tuple[float, float, float, float]  # pixels, cut to the picture
    full_area: float  # area before cutting, to tell how much is outside the picture
    depth: float  # meters in front of the camera, at the box center
    points: int  # LiDAR points inside the 3D box
    near: float = 0.0  # meters in front of the camera, at the nearest corner of the box
    lateral: float = 0.0  # meters to the right of the camera, at the box center


@dataclass(frozen=True)
class LabeledFrame:
    image: Path
    timestamp_ns: int
    labels: list[Label]
    sweep_ns: int = 0  # time of the LiDAR sweep that the labels belong to


@dataclass(frozen=True)
class Camera:
    mount: Any  # 4 x 4: camera -> car
    matrix: Any  # 3 x 3 pinhole matrix; the published pictures are already undistorted
    width: int
    height: int


def rotation(qw: float, qx: float, qy: float, qz: float) -> Any:
    """Rotation matrix of a unit quaternion."""
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def pose(row: dict[str, Any]) -> Any:
    """4 x 4 matrix that moves points from the row's own frame to its parent frame."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation(row["qw"], row["qx"], row["qy"], row["qz"])
    matrix[:3, 3] = row["tx_m"], row["ty_m"], row["tz_m"]
    return matrix


def project(corners: Any, intrinsics: Any) -> tuple[float, float, float, float] | None:
    """2D box around a 3D box given as eight camera-frame corners, or None if it is behind."""
    points = [c for c in corners if c[2] >= NEAR]
    for a, b in _EDGES:
        p, q = corners[a], corners[b]
        if (p[2] < NEAR) != (q[2] < NEAR):
            points.append(p + (q - p) * (NEAR - p[2]) / (q[2] - p[2]))
    if not points:
        return None
    pixels = np.array(points) @ intrinsics.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    (x1, y1), (x2, y2) = pixels.min(axis=0), pixels.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def nearest(times: Any, wanted: int) -> int:
    """Index of the closest value in a sorted array."""
    after = int(np.searchsorted(times, wanted))
    options = [i for i in (after - 1, after) if 0 <= i < len(times)]
    return min(options, key=lambda i: abs(int(times[i]) - wanted))


def read_rows(path: Path) -> list[dict[str, Any]]:
    from pyarrow import feather

    rows: list[dict[str, Any]] = feather.read_table(path).to_pylist()
    return rows


def sweep_times(annotations: list[dict[str, Any]], step: int) -> list[int]:
    return sorted({row["timestamp_ns"] for row in annotations})[::step]


def load_camera(root: Path, camera: str) -> Camera:
    mount, lens = (
        next(r for r in read_rows(root / "calibration" / name) if r["sensor_name"] == camera)
        for name in ("egovehicle_SE3_sensor.feather", "intrinsics.feather")
    )
    matrix = np.array(
        [[lens["fx_px"], 0, lens["cx_px"]], [0, lens["fy_px"], lens["cy_px"]], [0, 0, 1]]
    )
    return Camera(pose(mount), matrix, int(lens["width_px"]), int(lens["height_px"]))


def sweep_to_camera(camera: Camera, poses: dict[int, Any], sweep: int, taken: int) -> Any:
    """Move points from the car at sweep time to the camera at picture time."""
    return np.linalg.inv(camera.mount) @ np.linalg.inv(pose(poses[taken])) @ pose(poses[sweep])


def load_lidar(root: Path, camera: Camera, frame: LabeledFrame) -> Any:
    """Reference depth: rows of (x pixel, y pixel, depth in meters), or no rows without a sweep."""
    path = root / "sensors" / "lidar" / f"{frame.sweep_ns}.feather"
    if not path.exists():
        return np.empty((0, 3))
    from pyarrow import feather

    table = feather.read_table(path)
    points = np.stack([np.asarray(table[c], dtype=float) for c in "xyz"], axis=1)
    poses = {r["timestamp_ns"]: r for r in read_rows(root / "city_SE3_egovehicle.feather")}
    move = sweep_to_camera(camera, poses, frame.sweep_ns, frame.timestamp_ns)
    points = points @ move[:3, :3].T + move[:3, 3]
    points = points[points[:, 2] > 1]
    pixels = points @ camera.matrix.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    inside = (pixels >= 0).all(axis=1) & (pixels < [camera.width, camera.height]).all(axis=1)
    return np.column_stack([pixels[inside], points[inside, 2]])


def load_drive(root: Path, camera: str, step: int) -> tuple[list[LabeledFrame], int, int]:
    """Return the labeled frames of one drive, in time order, with the picture width and height.

    A sweep without a picture is left out, because its labels cannot be placed on any picture.
    """
    annotations = read_rows(root / "annotations.feather")
    poses = {r["timestamp_ns"]: r for r in read_rows(root / "city_SE3_egovehicle.feather")}
    rig = load_camera(root, camera)
    width, height = rig.width, rig.height
    images = sorted((root / "sensors" / "cameras" / camera).glob("*.jpg"))
    times = np.array([int(p.stem) for p in images])
    by_sweep: dict[int, list[dict[str, Any]]] = {}
    for row in annotations:
        by_sweep.setdefault(row["timestamp_ns"], []).append(row)

    frames = []
    for sweep in sweep_times(annotations, step):
        index = nearest(times, sweep)
        taken = int(times[index])
        if abs(taken - sweep) > MAX_OFFSET_NS:
            continue  # the recording has a gap; the caller can compare the frame count
        to_camera = sweep_to_camera(rig, poses, sweep, taken)
        labels = []
        for row in by_sweep[sweep]:
            group = CATEGORY_GROUP.get(row["category"])
            if group is None:
                continue
            corners = _CORNERS * [row["length_m"], row["width_m"], row["height_m"]]
            moved = to_camera @ pose(row)
            in_camera = corners @ moved[:3, :3].T + moved[:3, 3]
            raw = project(in_camera, rig.matrix)
            if raw is None:
                continue
            box = (max(raw[0], 0), max(raw[1], 0), min(raw[2], width), min(raw[3], height))
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            area = (raw[2] - raw[0]) * (raw[3] - raw[1])
            labels.append(
                Label(
                    row["track_uuid"],
                    group,
                    box,
                    area,
                    float(moved[2, 3]),
                    int(row["num_interior_pts"]),
                    float(in_camera[:, 2].min()),
                    float(moved[0, 3]),
                )
            )
        frames.append(LabeledFrame(images[index], taken, labels, sweep))
    return frames, width, height
