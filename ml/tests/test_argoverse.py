from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.argoverse import _CORNERS, Label, nearest, pose, project
from ml.prepare_argoverse import choose, fetch

LENS = np.array([[1000.0, 0, 500], [0, 1000, 500], [0, 0, 1]])


def row(**values: float) -> dict[str, Any]:
    return {"qw": 1, "qx": 0, "qy": 0, "qz": 0, "tx_m": 0, "ty_m": 0, "tz_m": 0, **values}


def test_pose_turns_then_moves() -> None:
    half = np.sqrt(0.5)  # 90 degrees about z: x becomes y
    moved = pose(row(qw=half, qz=half, tx_m=5)) @ [1, 0, 0, 1]
    assert moved == pytest.approx([5, 1, 0, 1])


def test_project_uses_the_nearest_face() -> None:
    box = project(_CORNERS * 2 + [0, 0, 11], LENS)  # 2 m cube, front face 10 m away
    assert box == pytest.approx((400, 400, 600, 600))


def test_project_cuts_boxes_at_the_camera_and_skips_boxes_behind() -> None:
    crossing = project(_CORNERS * 2 + [3, 0, 0.5], LENS)
    assert crossing is not None
    assert crossing[0] > 500
    assert project(_CORNERS - [0, 0, 5], LENS) is None


def test_nearest() -> None:
    times = np.array([0, 50, 100])
    assert [nearest(times, t) for t in (-5, 30, 60, 500)] == [1 - 1, 1, 1, 2]


def test_visible_share_counts_hidden_and_cut_off_parts() -> None:
    from ml.evaluate_tracking import visible_share

    far = Label("far", "person", (0, 0, 10, 10), 200.0, 20, 9)  # half is outside the picture
    near = Label("near", "vehicle", (0, 0, 5, 10), 50.0, 10, 9)
    assert visible_share(far, [far]) == pytest.approx(0.5)
    assert visible_share(far, [far, near]) == pytest.approx(0.25)
    assert visible_share(near, [far, near]) == pytest.approx(1)


def test_drives_are_separate_and_repeatable() -> None:
    config = {"seed": 1, "tracking_dev": 3, "tracking_test": 4}
    names = [str(n) for n in range(20)]
    chosen = choose(names, config)
    assert chosen == choose(names[::-1], config)
    assert len(set(chosen["tracking_dev"]) | set(chosen["tracking_test"])) == 7


def test_wrong_checksum_is_rejected_and_nothing_is_saved(tmp_path: Path) -> None:
    source = tmp_path / "file.bin"
    source.write_bytes(b"changed")
    target = tmp_path / "out" / "file.bin"
    with pytest.raises(ValueError, match="Checksum"):
        fetch(tmp_path.as_uri(), "file.bin", "0" * 32, target)
    assert not target.exists()
