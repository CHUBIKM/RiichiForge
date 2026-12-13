"""Offline controls for the short Transformer benchmark."""

import runpy
from pathlib import Path

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "bench/transformer/audit_tx.py")
)
base = api["BASE"]
root = api["DEFAULT"]


def test_transformer_recorded_trials():
    results = api["audit"]()
    for n in api["SIZES"]:
        r = results[str(n)]
        assert r["fixed"]["win_rate"] > 0.8 and r["live"]["win_rate"] > 0.8
        assert r["fixed"]["full"]["rate"]["median"] > 0


@pytest.mark.parametrize(
    "field,bad",
    [
        ("seconds", 0.0),
        ("count", 42),
        ("drift", 0.1),
        ("param_rmse", float("nan")),
        ("adam_steps", 1),
        ("loss", "0" * 64),
    ],
)
def test_changed_trial_rejected(field, bad):
    record = api["read"](root / "learner-4096.json")
    record["trials"][4]["full"][field] = bad
    with pytest.raises(AssertionError):
        api["fixed"](record, api["read"](base / "norm-4096.json"))


def test_reject_changed_rollout_or_order():
    for meta, key in (("info", "permutation"), ("work", "trace")):
        record = api["read"](root / "learner-512.json")
        target = record["info"] if meta == "info" else record["info"]["work"]
        target[key] = "d" * 64
        with pytest.raises(AssertionError):
            api["fixed"](record, api["read"](base / "norm-512.json"))


def test_unmeasured_warmup():
    record = api["read"](root / "learner-8192.json")
    ref = api["read"](base / "norm-8192.json")
    value = api["fixed"](record, ref)
    record["trials"][0]["baseline"]["seconds"] *= 2
    assert api["fixed"](record, ref) == value
