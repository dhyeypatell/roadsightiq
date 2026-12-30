from pathlib import Path

import pytest
import yaml

from ml import train
from ml.taxonomy import PROJECT_CLASSES, coco_index_to_project_id


def test_training_names_keep_project_ids_and_match_coco_spelling(tmp_path: Path) -> None:
    data = train.training_data(tmp_path)
    assert data["names"][6] == "traffic light"
    # A fine-tuned model must map back to the same IDs that it was trained with.
    assert coco_index_to_project_id(data["names"]) == {i: i for i in range(len(PROJECT_CLASSES))}


def test_training_never_references_the_held_out_split(tmp_path: Path) -> None:
    assert "holdout" not in yaml.safe_dump(train.training_data(tmp_path / "dataset"))


def test_training_refuses_files_missing_from_the_manifest(tmp_path: Path) -> None:
    for folder in ("images/train", "labels/train", "manifests"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "manifests" / "train.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "images" / "train" / "leaked.jpg").write_bytes(b"x")
    with pytest.raises(RuntimeError, match=r"leaked\.jpg"):
        train.verify_training_data(tmp_path)


def test_existing_run_is_never_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pilot").mkdir()
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr("sys.argv", ["train", "--name", "pilot"])
    with pytest.raises(SystemExit, match="already exists"):
        train.main()


def test_input_size_must_fit_the_model_stride(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr("sys.argv", ["train", "--name", "new", "--imgsz", "950"])
    with pytest.raises(SystemExit):
        train.main()
    assert "multiple of 32" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
