"""Audit the FP32 short-Transformer benchmark on CPU. No private buffers needed."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from deep.audit import check_special, check_live, gradients, stats  # noqa: E402

BASE = ROOT / "bench/results/deep-2026-12-13/transformer"
DEFAULT = ROOT / "bench/results/transformer-2026-12-14"
SIZES = (512, 4096, 8192)
ARMS = ("baseline", "attention", "ffn", "full", "jax")


def read(p):
    if not p.exists():
        matches = list(p.parent.glob(f"{p.stem}-[0-9]*.json"))
        if len(matches) != 1:
            raise ValueError(f"expected one trial for {p}")
        p = matches[0]
    return json.loads(p.read_text())


def fixed(record, ref):
    info = record["info"]
    m = info["work"]
    count = m["count"]
    for key in ("batch", "kind", "scale", "initial", "device", "params", "mahjax"):
        assert info[key] == m[key] == ref[key]
    assert (
        info["jax"] == ref["versions"]["jax"]
        and info["permutation"] == ref["permutation"]
    )
    assert m["seed"] == ref["seed"] and m["ticks"] == ref["ticks"]
    assert count == ref["cuda"]["steps"] and sum(m["hist"]) == ref["cuda"]["hands"]
    assert sum(m["hist"][1:3]) == ref["cuda"]["wins"]
    for key in ("trace", "pay"):
        assert m[key] == ref["cuda"][key]
    gradients(info["autograd"])
    rows = record["trials"]
    assert tuple(info["modes"]) == ARMS and len(rows) == info["repeat"] + 1 == 6
    for i, row in enumerate(rows):
        shift = i % len(ARMS)
        assert tuple(row) == ARMS[shift:] + ARMS[:shift]
        for key, r in row.items():
            assert r["count"] == count and r["adam_steps"] == 2 * math.ceil(
                count / 8192
            )
            assert (
                r["post"] == rows[0][key]["post"] and r["loss"] == rows[0][key]["loss"]
            )
            assert r["post"] != info["initial"] and len(bytes.fromhex(r["post"])) == 32
            assert len(bytes.fromhex(r["loss"])) == 32 and 0 < r["seconds"] < math.inf
            assert 0 <= r["drift"] < 1e-4 and 0 <= r["loss0_error"] < 1e-4
            assert 0 <= r["param_rmse"] <= r["max_weight_error"] < math.inf
            if key != "jax":
                assert set(r["phases"]) == {"compact", "gae", "verify", "train"}
                stats(list(r["phases"].values()))
        for field in ("loss", "post"):
            assert row["baseline"][field] == row["attention"][field]
            assert row["ffn"][field] == row["full"][field]
    for name, prior in (("jax", "shared"), ("baseline", "cuda")):
        assert rows[0][name]["post"] == ref["trials"][0][prior]["post"]
    timed = rows[1:]
    out = dict(
        decisions=count,
        updates=rows[0]["full"]["adam_steps"],
        win_rate=sum(m["hist"][1:3]) / sum(m["hist"]),
    )
    for key in ARMS:
        out[key] = dict(
            seconds=stats([r[key]["seconds"] for r in timed]),
            rate=stats([count / r[key]["seconds"] for r in timed]),
            speedup=stats([r[key]["seconds"] / r["full"]["seconds"] for r in timed]),
            phases={
                k: median(r[key]["phases"][k] for r in timed)
                for k in timed[0][key]["phases"]
            },
            max_weight_error=rows[0][key]["max_weight_error"],
            rmse=rows[0][key]["param_rmse"],
        )
    return out


def audit(root=DEFAULT):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    results = {}
    for n in SIZES:
        ref = read(BASE / f"norm-{n}.json")
        result = fixed(read(root / f"learner-{n}.json"), ref)
        raw = read(root / f"live-{n}.json")
        assert raw["fused_transformer"] and raw["split_norm"]
        live = check_live(raw, ref)
        live["per_update"] = stats([r["jax_s"] / r["cuda_s"] for r in raw["runs"][1:]])
        live["drift"] = max(max(r["drift"], r["jax_drift"]) for r in raw["runs"][1:])
        results[str(n)] = dict(fixed=result, live=live)
    ref = read(BASE / "norm-8192.json")
    end = read(root / "e2e-8192.json")
    assert end["fused_transformer"] and end["matching_games"] == 8192
    assert (
        end["trials"][0]["cuda"]["post"]
        == read(root / "learner-8192.json")["trials"][0]["full"]["post"]
    )
    learn, results["e2e"], quality = check_special(ref, end)
    results["e2e"]["same_buffer"] = learn["rate"]
    checks = read(root / "validation.json")
    assert checks["initial"] == ref["initial"]
    assert [r["n"] for r in checks["trials"]] == [1, 17, 512, 4096, 8192]
    for r in checks["trials"]:
        assert r["attention_differences"] == [0, 0, 0] and r["output_differences"] == 0
        assert r["max_abs"] == 0 and 0 <= r["relative_grad"] < 1e-4
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    d = audit(a.root)
    for n in SIZES:
        f = d[str(n)]["fixed"]
        print(
            n,
            "decisions/s",
            *[round(f[k]["rate"]["median"]) for k in ("baseline", "jax", "full")],
            "vs JAX",
            round(f["jax"]["speedup"]["median"], 3),
            "live",
            round(d[str(n)]["live"]["speedup"], 3),
        )
    print("End to end", round(d["e2e"]["rate"], 3))
    if a.out:
        a.out.write_text(json.dumps(d, indent=2) + "\n")
