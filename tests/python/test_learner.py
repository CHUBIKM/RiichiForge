"""The public measurement records contain no raw trajectories or learned weights."""

from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "bench/learner/audit.py")
)
root = api["DEFAULT"]


def test_learner_measurements():
    result = api["audit"]()
    assert set(result) == {"512", "4096", "8192"}
    assert result["8192"]["fixed"]["optimizer_steps"] == 1302
    assert all(0.8 < r["live"]["rate"] < 0.95 for r in result.values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("seconds", 0),
        ("drift", 0.1),
        ("updates", 1),
        ("loss", "0" * 64),
        ("weight_rmse", float("nan")),
    ],
)
def test_invalid_learner_measurement(key, value):
    data = api["read"](root / "learn-512.json")
    ref = api["read"](root.parent / "tenhou-policy-2026-12-13/native_update-512.json")
    data["runs"][2]["fused"][key] = value
    with pytest.raises(AssertionError):
        api["fixed"](data, ref, 512)


def test_adam_must_not_restart():
    data = api["read"](root / "live-8192.json")
    ref = api["read"](root.parent / "tenhou-policy-2026-12-13/native_update-8192.json")
    data["runs"][3]["adam_step"] = data["runs"][3]["steps"]
    with pytest.raises(AssertionError):
        api["live"](data, ref, 8192)


def test_reject_changed_permutation():
    ref = api["read"](root.parent / "tenhou-policy-2026-12-13/native_update-4096.json")
    data = api["read"](root / "e2e-4096.json")
    data["permutation"] = "a" * 64
    with pytest.raises(AssertionError):
        api["end_to_end"](data, ref, 4096, api["read"](root / "learn-4096.json"))
