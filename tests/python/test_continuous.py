"""CPU checks for independent state chains and correct accounting."""

from pathlib import Path
import runpy
import numpy as np
import pytest

folder = Path(__file__).resolve().parents[2] / "bench/continuous"
audit = runpy.run_path(str(folder / "audit_continuous.py"))
state = runpy.run_path(str(folder / "state.py"))


def test_state_rejects_malformed_or_mismatched_checkpoints(tmp_path):
    model = {tag + "/w": np.arange(1, 7, dtype=np.float32) for tag in ("p", "m", "v")}
    model["step"] = np.array(11, np.int64)
    for name in ("cuda", "jax"):
        check = state["write"](tmp_path, name + "-0", model)
        assert state["summarize"](model) == state["summarize"](check)
    after = state["summarize"](model)
    record = dict(history=[{k: dict(after=after) for k in ("cuda", "jax")}])
    restored = state["load_pair"](tmp_path, 0, record, model)
    assert restored["cuda"]["step"] == 11 and restored["jax"]["step"] == 11
    for bad in (
        {"v/w": -model["v/w"]},
        {"m/w": model["m/w"][:-1]},
        {"p/w": model["p/w"].astype(np.float16)},
        {"step": np.array(-1, np.int64)},
    ):
        with pytest.raises(ValueError):
            state["check_state"]({**model, **bad}, model)
    np.savez(tmp_path / "cuda-0.npz", **{**model, "m/w": model["m/w"] * 2})
    with pytest.raises(ValueError, match="differs"):
        state["load_pair"](tmp_path, 0, record, model)


def test_independent_timing_and_state_carry():
    d, records = audit["audit"]()
    assert len(d["runs"]) == 14 and len(records) == 428
    assert sum(r["warmup"] for r in records) == 28
    for r in d["runs"]:
        assert r["cuda"]["seconds"] > r["cuda"]["learn_s"] > 0
        assert r["jax"]["last_step"] > r["jax"]["updates"]
        assert r["speed"]["full"] == pytest.approx(r["cuda"]["full"] / r["jax"]["full"])


@pytest.mark.parametrize(
    "field,value",
    [
        (["before", "m"], "0" * 64),
        (["before", "v"], "1" * 64),
        (["after", "step"], 3),
        (["mean_loss"], float("nan")),
        (["drift"], 0.3),
        (["open_seats"], 0),
        (["total_s"], 0.1),
        (["updates"], 0),
        (["restored"], False),
    ],
)
def test_broken_continuation_is_rejected(field, value):
    p = audit["DATA"] / "base/resnet-4096-93011.json"
    d = audit["read"](p)
    row = d["history"][5]["jax"]
    for key in field[:-1]:
        row = row[key]
    row[field[-1]] = value
    with pytest.raises(AssertionError):
        audit["validate"](d, "resnet", 4096, 3e-4)


def test_warmup_not_counted_and_throughput_is_pooled():
    p = audit["DATA"] / "base/transformer-512-93011.json"
    d = audit["read"](p)
    first = d["history"][0]
    for side in audit["BACKENDS"]:
        first[side]["collect_s"] += 1000
        first[side]["total_s"] += 1000
    report = audit["summarize"](d, "transformer", 512, 3e-4)
    cuda = [r["cuda"] for r in d["history"][1:]]
    assert report["cuda"]["full"] == pytest.approx(
        sum(r["decisions"] for r in cuda) / sum(r["total_s"] for r in cuda)
    )


def test_unstable_layout_excluded():
    path = audit["DATA"] / "controls/transformer-all-shapes.json"
    d = audit["read"](path)
    with pytest.raises(AssertionError):
        audit["control"](d, "transformer")
