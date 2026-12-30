from pathlib import Path

import pytest

from ml import evaluate
from ml.benchmark import summarize


def test_holdout_needs_explicit_confirmation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["evaluate", "--split", "holdout"])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert "--final" in capsys.readouterr().err


def test_speed_summary_shows_the_spread_between_rounds() -> None:
    assert summarize([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]]) == {
        "p50_ms": 4.0,
        "p95_ms": 6.8,
        "lowest_round_p50_ms": 2.0,
        "highest_round_p50_ms": 6.0,
    }


def test_code_revision_is_unknown_outside_a_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(evaluate, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert evaluate.git_revision() == "unknown"
