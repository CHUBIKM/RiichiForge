"""CPU checks for the conditional call counters and the benchmark protocol."""

from pathlib import Path
import json
import runpy

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[2] / "bench/open_bc"
audit = runpy.run_path(str(SOURCE / "audit_open.py"))
describe = runpy.run_path(str(SOURCE / "actions.py"))["describe"]
DATA = audit["DEFAULT"]


def test_unique_player_hands_with_repeated_calls():
    # One table has two calls by one actor, then another player calls.
    # A new hand and a simultaneous second table must not collapse into it.
    buf = np.zeros((4, 2, 126), np.int8)
    rounds = np.zeros((4, 2), np.int32)
    for i, (t, seat, action, serial) in enumerate(
        [
            (0, 2, 75, 0),
            (1, 2, 78, 0),
            (2, 1, 77, 0),
            (3, 2, 78, 1),
            (0, 2, 75, 0),
            (1, 1, 84, 0),
        ]
    ):
        table = int(i >= 4)
        buf[t, table, 124:] = seat, action
        buf[t, table, 37 + (75 if action == 84 else action)] = 1
        buf[t, table, 37 + 84] = 1
        rounds[t, table] = serial
    d = describe(buf, rounds, 3)
    assert d["open_calls"] == 5 and d["calls_offered"] == 6 and d["declined"] == 1
    assert d["seat_hist"] == [8, 3, 1, 0, 0]
    assert d["hand_hist"] == [0, 2, 1, 0, 0]
    buf[0, 0, 125] = 74
    with pytest.raises(AssertionError):
        describe(buf, rounds, 3)


def test_open_results_are_paired():
    report = audit["audit_open"]()
    assert len(report["results"]) == 9
    for row in report["results"]:
        assert min(row["chi"], row["pon"], row["kan"]) > 0
        assert 0 < row["uptake"] < 1
        assert 0 < row["seat_rate"] <= row["any_exposed"] <= 1
        assert min(row["cuda_win"], row["jax_win"]) > 0.8
        assert row["matching_games"] / row["tables"] > 0.99
    for k, r in report["holdout"]["models"].items():
        assert r["given_call"] > r["given_pass"]
        assert r["brier"] < r["constant_brier"]
        assert report["fresh"][k]["low"] > 0.8


@pytest.mark.parametrize(
    "key", ["seat_hist", "hand_hist", "action_counts", "trace", "declined"]
)
def test_reject_corrupt_call_counts(tmp_path, key):
    folder = DATA / "mlp"
    rec = json.loads((folder / "actions-8192.json").read_text())
    tr = json.loads((folder / "train-8192.json").read_text())
    work = tmp_path / "mlp"
    work.mkdir()
    (work / "train-8192.json").write_text(json.dumps(tr))
    if key == "trace":
        rec[key] = "0" * 64
    elif key == "declined":
        rec[key] += 1
    else:
        rec[key][0] += 1
    (work / "actions-8192.json").write_text(json.dumps(rec))
    with pytest.raises(AssertionError):
        audit["verify_composition"](
            work,
            dict(
                tables=8192,
                cuda_hands=tr["cuda"]["hands"],
                cuda_decisions=tr["cuda"]["steps"],
            ),
        )


def test_distinct_claim_opportunities_with_options_and_pass():
    # Two chi variants and pon on one response still form one opportunity.
    buf = np.zeros((3, 1, 126), np.int8)
    buf[:, 0, [37 + i for i in (75, 78, 79, 84)]] = 1
    buf[:, 0, 124] = [1, 2, 1]
    buf[:, 0, 125] = [84, 79, 75]
    d = describe(buf, np.zeros((3, 1), np.int32), 1)
    assert d["open_calls"] == 2 and d["calls_offered"] == 3 and d["declined"] == 1
    assert d["seat_hist"] == [2, 2, 0, 0, 0]
    assert d["hand_hist"] == [0, 0, 1, 0, 0]
    assert audit["calls"](d["action_counts"]) == dict(chi=1, pon=1, kan=0)


def test_zero_and_multiple_closed_kans_are_not_open_calls():
    x = np.zeros((4, 1, 126), np.int8)
    for j, a in enumerate([37, 38, 71, 84]):
        x[j, 0, 37 + a] = 1
        x[j, 0, 125] = a
    d = describe(x, np.zeros((4, 1), np.int32), 1)
    assert d["seat_hist"] == [4, 0, 0, 0, 0]
    assert d["open_calls"] == d["calls_offered"] == 0
    assert d["hand_hist"] == [1, 0, 0, 0, 0]
