from importlib.util import find_spec

import pytest

from ml.track_metrics import Tracked, Truth, score_clip

pytestmark = pytest.mark.skipif(find_spec("lap") is None, reason="ml group not installed")
A, B = (0.0, 0.0, 10.0, 10.0), (50.0, 0.0, 60.0, 10.0)


def test_perfect_tracking() -> None:
    truth = [[Truth("a", A), Truth("b", B)]] * 4
    result = score_clip(truth, [[Tracked(2, B), Tracked(1, A)]] * 4, 0.5).summary()
    assert (result["idf1"], result["mota"], result["id_switches"]) == (1, 1, 0)
    assert result["true_objects"] == 2


def test_new_id_halfway_costs_half_the_identity_score_and_one_switch() -> None:
    result = score_clip([[Truth("a", A)]] * 4, [[Tracked(i, A)] for i in (1, 1, 2, 2)], 0.5)
    assert result.summary()["idf1"] == 0.5
    assert result.switches == 1
    assert result.matches == 4


def test_swapped_ids_are_two_switches() -> None:
    frames = [[Tracked(1, A), Tracked(2, B)]] * 2 + [[Tracked(2, A), Tracked(1, B)]]
    result = score_clip([[Truth("a", A), Truth("b", B)]] * 3, frames, 0.5)
    assert result.switches == 2
    assert result.identity_matches == 4


def test_gap_without_id_change_is_missed_but_not_a_switch() -> None:
    result = score_clip([[Truth("a", A)]] * 3, [[Tracked(1, A)], [], [Tracked(1, A)]], 0.5)
    assert (result.switches, result.matches, result.truth) == (0, 2, 3)
    assert result.summary()["idf1"] == pytest.approx(0.8)


def test_ignored_labels_count_neither_way() -> None:
    truth = [[Truth("a", A), Truth("far", B, ignored=True)]]
    found = score_clip(truth, [[Tracked(1, A), Tracked(2, B)]], 0.5).summary()
    missed = score_clip(truth, [[Tracked(1, A)]], 0.5).summary()
    assert found["idf1"] == missed["idf1"] == 1
    small = [[Tracked(1, A), Tracked(2, (52.0, 2.0, 55.0, 5.0))]]
    assert score_clip(truth, small, 0.5).predicted == 1


def test_poor_overlap_is_missed_and_false() -> None:
    result = score_clip([[Truth("a", A)]], [[Tracked(1, (8.0, 0.0, 18.0, 10.0))]], 0.5).summary()
    assert (result["idf1"], result["mota"]) == (0, -1)


def test_empty_clip_has_no_score() -> None:
    assert score_clip([[]], [[]], 0.5).summary()["idf1"] is None
