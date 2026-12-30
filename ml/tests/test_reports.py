from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ml.checkpoints import load_spec
from ml.inference import detect_and_count_invalid
from ml.reports import write_report
from ml.taxonomy import COCO_TO_PROJECT


def test_existing_report_is_kept_unless_overwrite_is_explicit(tmp_path: Path) -> None:
    report = tmp_path / "new" / "report.json"
    write_report(report, "first", overwrite=False)
    with pytest.raises(FileExistsError, match="--overwrite"):
        write_report(report, "second", overwrite=False)
    assert report.read_text(encoding="utf-8") == "first"
    write_report(report, "second", overwrite=True)
    assert report.read_text(encoding="utf-8") == "second"


class Values(list[Any]):
    """Stands in for a tensor."""

    def tolist(self) -> list[Any]:
        return list(self)


def test_invalid_box_is_dropped_and_counted_without_losing_the_others() -> None:
    boxes = SimpleNamespace(
        cls=Values([0, 0]),
        conf=Values([0.9, 0.002]),
        xyxyn=Values([[0.1, 0.2, 0.3, 0.4], [1.0, 0.2, 1.1, 0.4]]),  # second clips to zero width
    )
    model = SimpleNamespace(
        names=dict(enumerate(COCO_TO_PROJECT)),
        predict=lambda **_: [SimpleNamespace(boxes=boxes)],
    )
    found, invalid = detect_and_count_invalid(model, Path("unused.jpg"), load_spec(), "cpu")
    assert [d.confidence for d in found] == [0.9]
    assert invalid == 1
