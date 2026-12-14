"""CPU verification of the log-free experiment and its paired statistics."""

from pathlib import Path
import json
import runpy
import shutil
import pytest

module = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "bench/heuristic/audit.py")
)
DATA = module["DEFAULT"]


def test_synthetic_workload():
    report = module["audit"]()
    primary = report["efficient"]
    assert primary["train"]["games"] == 20480
    assert primary["held_out"]["games"] == 4096
    assert len(primary["results"]) == 9
    assert len(report["synthetic"]["results"]) == 3
    for r in primary["results"]:
        assert min(r["cuda_win"], r["jax_win"]) > 0.80
        assert r["matching_games"] / r["tables"] >= 0.99


def test_paired_ratios():
    # Do not substitute the ratio of median rates.
    r = module["paired"]((4, 2), [(1, 1), (4, 2), (2, 5), (3, 4), (8, 6)])
    assert r["ratio"] == 2.0
    assert r["cuda"] / r["jax"] != r["ratio"]
    assert r["low"] == 1.0 and r["high"] == 5.0


@pytest.fixture
def cohort(tmp_path):
    d = tmp_path / "efficient"
    m = d / "mlp"
    m.mkdir(parents=True)
    shutil.copyfile(DATA / "efficient/teacher.json", d / "teacher.json")
    for name in ("bc.json", "train-8192.json", "infer-8192.json"):
        shutil.copyfile(DATA / "efficient/mlp" / name, m / name)
    return d


def check(folder):
    data = module["teacher"](folder)
    bc = module["clone"](folder / "mlp", data)
    inputs = module["read"](DATA / "inputs.json")["efficient"]["inputs"]
    return module["measure"](folder / "mlp", 8192, bc, data, {8192: inputs["8192"]})


def test_exclude_warmup_and_distinguish_shared_from_end_to_end(cohort):
    ref = check(cohort)
    path = cohort / "mlp/train-8192.json"
    d = json.loads(path.read_text())
    d["trials"][0]["shared"]["jax_s"] *= 20
    d["trials"][0]["cuda"]["collect_s"] *= 20
    path.write_text(json.dumps(d))
    assert check(cohort) == ref
    for pair in d["trials"][1:]:
        pair["shared"]["jax_s"] *= 2
    path.write_text(json.dumps(d))
    changed = check(cohort)
    assert changed["learner"]["ratio"] == 2 * ref["learner"]["ratio"]
    assert changed["end_to_end"] == ref["end_to_end"]


@pytest.mark.parametrize(
    "name,path,value",
    [
        ("teacher.json", ["shards", 5, "split"], "train"),
        ("mlp/bc.json", ["source"], "0" * 64),
        ("mlp/infer-8192.json", ["input_sha256"], "0" * 64),
        ("mlp/train-8192.json", ["initial"], "0" * 64),
        ("mlp/train-8192.json", ["trials", 3, "jax", "optimizer_steps"], -1),
        ("mlp/train-8192.json", ["trials", 2, "shared", "jax_s"], 0),
        ("mlp/train-8192.json", ["trials", 1, "cuda", "learn_s"], float("nan")),
        ("mlp/train-8192.json", ["trials", 4, "shared", "first_loss_error"], 1),
    ],
)
def test_reject_unpaired_or_invalid_data(cohort, name, path, value):
    f = cohort / name
    d = json.loads(f.read_text())
    cursor = d
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    f.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        check(cohort)
