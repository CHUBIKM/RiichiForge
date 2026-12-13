"""The public timing records must still describe matched workloads."""

from pathlib import Path
import runpy

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "bench/tenhou/audit_neural.py")
)
root = api["DEFAULT"]


def test_canonical_tenhou_policy():
    result = api["audit"](root)
    for group in result.values():
        for workload in ("inference", "train_pair", "native_update"):
            assert 0.80 < group[workload]["win_rate"] < 0.95


@pytest.mark.parametrize(
    "field,bad",
    [
        ("collect_s", float("nan")),
        ("learn_s", 0),
        ("losses", "a" * 64),
        ("trace", "b" * 64),
        ("post", "c" * 64),
        ("optimizer_steps", 1),
        ("steps", 123),
        ("hands", 2048),
    ],
)
def test_paired_training_rejects_changed_arm(field, bad):
    data = api["read"](root / "train_pair-4096.json")
    data["updates"][2]["cuda"][field] = bad
    with pytest.raises(AssertionError):
        api["continuous"](data)


def test_native_update_different_trajectory():
    data = api["read"](root / "native_update-512.json")
    data["measurements"][4]["mahjax"]["trace"] = "0" * 64
    with pytest.raises(AssertionError):
        api["native"](data)


def test_score_mismatch_rejected():
    data = api["read"](root / "inference-512.json")
    data["measurements"][1]["mahjax_jax"]["nll"] += 0.2
    with pytest.raises(AssertionError):
        api["inference"](data)


def test_warmup_excluded_from_report():
    data = api["read"](root / "train_pair-512.json")
    expected = api["continuous"](data)
    data["updates"][0]["mahjax"]["collect_s"] *= 100
    assert api["continuous"](data) == expected
