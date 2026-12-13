"""Offline controls must fail closed on broken pairing and timing data."""

from pathlib import Path
import runpy

import pytest


@pytest.fixture(scope="module")
def api():
    root = Path(__file__).resolve().parents[2]
    return runpy.run_path(str(root / "bench/ablation/audit.py"))


def test_published_ablation_records(api):
    result = api["audit"](api["DEFAULT"])
    assert sum(x["steps"] for x in result["rules"].values()) == 7241072
    assert result["ppo"]["4096"]["pairs"] == 45
    assert result["ppo"]["512"]["pairs"] == 50


@pytest.mark.parametrize(
    "field,value",
    [
        ("post", "0" * 64),
        ("trace", "f" * 64),
        ("steps", 0),
        ("total_s", 0.0),
        ("different_fields", ["actions"]),
        ("weight_max_diff", 0.01),
        ("drift", 0.01),
    ],
)
def test_corrupted_paired_state_is_rejected(api, field, value):
    raw = api["read"](api["DEFAULT"] / "ppo-4096.json")
    raw["runs"][2][field] = value
    with pytest.raises(AssertionError):
        api["check_ppo"](raw, 4096)


def test_missing_rule_trial_is_rejected(api):
    raw = api["read"](api["DEFAULT"] / "rules.json")
    raw["cases"][0]["runs"].pop()
    with pytest.raises(AssertionError):
        api["check_rules"](raw, api["ROOT"] / "bench/results/workloads-2026-12-12")
