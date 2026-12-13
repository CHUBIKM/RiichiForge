"""Public timings must pair exactly across backend and schedule."""

from pathlib import Path
import runpy

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "bench/tenhou/audit_speed.py")
)
root = api["DEFAULT"]


def test_full_run_and_controls():
    report = api["audit"](root)
    for name in ("sorted", "random"):
        assert 0 < report[name]["dense_efficiency"] <= 1
        assert len(report[name]["backends"]) == 3
    assert len(report["schedule"]) == 6


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("result", "0" * 64),
        ("batch", "a" * 64),
        ("seconds", 0),
        ("seconds", float("nan")),
        ("prompts", 1),
        ("n", 500),
        ("order", "sorted"),
    ],
)
def test_reject_mispaired_timing(field, wrong):
    runs = {k: api["read"](root / f"{k}.json") for k in api["BACKENDS"]}
    runs["cuda"]["batches"][2][field] = wrong
    with pytest.raises(AssertionError):
        api["check_runs"](runs, 5, runs["cpu"]["info"]["inputs"])


def test_split_cannot_skip_tail():
    run = api["read"](root / "schedule.json")
    run["batches"][0]["sizes"].pop()
    with pytest.raises(AssertionError):
        api["schedule"](run, run["info"]["inputs"])
