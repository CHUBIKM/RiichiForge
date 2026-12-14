"""Recompute the FP32 benchmark and reject mismatched controls."""

import copy
from pathlib import Path
import runpy

import pytest

bench = Path(__file__).resolve().parents[2] / "bench"
audit = runpy.run_path(str(bench / "fast_infer/audit_fast.py"))
ROOT = audit["DEFAULT"]


def test_paired_inputs_and_post_update_checks():
    out = audit["audit"]()
    assert len(out["results"]) == 9
    assert sum("ablation" in row for row in out["results"]) == 6
    for row in out["results"]:
        assert row["cuda_win"] > 0.80 and 0.20 < row["seat_rate"] < 0.6
        assert row["output_error"] < 1e-4 and row["first_loss_error"] < 1e-4


def test_ablation_control_and_warmup():
    f = audit["read"](ROOT / "mlp/infer-8192.json")
    data = audit["read"](ROOT / "mlp/ablation-8192.json")
    check = audit["check_ablation"]
    ref = check(data, f)
    warm = copy.deepcopy(data)
    warm["trials"][0]["original"] *= 100
    assert check(warm, f) == ref
    for key, value in (
        ("initial", "bad"),
        ("input_sha256", "bad"),
        ("optimized_error", 0.1),
    ):
        with pytest.raises(AssertionError):
            check({**data, key: value}, f)
    data["trials"][2]["original"] = float("nan")
    with pytest.raises(AssertionError):
        check(data, f)
