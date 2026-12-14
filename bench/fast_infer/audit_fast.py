"""Verify identical workload provenance and recompute all paired FP32 rates offline."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "results/fast-infer-2026-12-14"
sys.path.insert(0, str(HERE.parent / "open_bc"))
from audit_open import (  # noqa: E402
    DEFAULT as BASE,
    KINDS,
    SIZES,
    METRICS,
    compute,
    data_info,
    read,
    verify_composition,
)


def check_ablation(control, observed):
    for k in (
        "batch",
        "kind",
        "initial",
        "params",
        "bc",
        "input_sha256",
        "source",
        "calls",
        "torch",
        "device",
        "cuda",
    ):
        assert control[k] == observed[k], k
    middle = "fuse_linear" if control["kind"] == "mlp" else "packed"
    modes = ["original", middle, "optimized"]
    assert control["modes"] == modes and len(control["trials"]) == 6
    for i, row in enumerate(control["trials"]):
        assert list(row) == modes[i % 3 :] + modes[: i % 3]
        assert all(0 < t < math.inf for t in row.values())
    assert control["original_error"] == 0
    assert all(0 <= control[mode + "_error"] < 1e-4 for mode in modes)
    assert len(control["pack_s"]) == 10 and all(
        0 < t < math.inf for t in control["pack_s"]
    )
    trials = control["trials"][1:]
    times = [1e6 * median(r[m] for r in trials) / control["calls"] for m in modes]
    ratios = [r["original"] / r["optimized"] for r in trials]
    return dict(
        original_us=times[0],
        middle_us=times[1],
        optimized_us=times[2],
        speedup=median(ratios),
        low=min(ratios),
        high=max(ratios),
        max_error=control["optimized_error"],
        pack_us=1e6 * median(control["pack_s"]),
    )


def check_case(root, base, k, n, data):
    folder = root / k
    prev = base / k
    infer = read(folder / f"infer-{n}.json")
    old_infer = read(prev / f"infer-{n}.json")
    train = read(folder / f"train-{n}.json")
    old_train = read(prev / f"train-{n}.json")
    for key in (
        "initial",
        "bc",
        "source",
        "batch",
        "input_sha256",
        "kind",
        "scale",
        "params",
        "calls",
    ):
        assert infer[key] == old_infer[key], key
    assert infer["job"] == train["job"]
    for row in (infer, train):
        assert row.get("inference_impl") == (
            "PackedPolicy" if k != "transformer" else None
        )
    for key in (
        "initial",
        "seed",
        "permutation",
        "ticks",
        "params",
        "cuda",
        "jax",
        "matching_games",
        "matching_pay",
        "specialized_learning",
        "fused_transformer",
        "split_norm",
    ):
        assert train[key] == old_train[key], (k, n, key)
    for i, row in enumerate(infer["trials"]):
        assert list(row) == (["cuda", "jax"] if i % 2 == 0 else ["jax", "cuda"])
        assert all(0 < t < math.inf for t in row.values())
    for i, row in enumerate(train["trials"]):
        assert list(row) == (
            ["cuda", "shared", "jax"] if i % 2 == 0 else ["jax", "cuda", "shared"]
        )
    z = compute(root, k, n, data, composition=False)
    z.update(verify_composition(prev, z))
    original = compute(base, k, n, data, composition=False)
    z["previous_inference_ratio"] = original["inference"]["ratio"]
    z["previous_inference_cuda"] = original["inference"]["cuda"]
    z["previous_end_to_end_cuda"] = original["end_to_end"]["cuda"]
    z["previous_end_to_end_ratio"] = original["end_to_end"]["ratio"]
    z["equal_post"] = all(
        now["cuda"]["post"] == old["cuda"]["post"]
        for now, old in zip(train["trials"], old_train["trials"], strict=True)
    )
    if k != "transformer":
        z["ablation"] = check_ablation(read(folder / f"ablation-{n}.json"), infer)
    return z


def audit(root=DEFAULT, base=BASE):
    data = data_info(base)
    report = {
        "results": [check_case(root, base, k, n, data) for k in KINDS for n in SIZES]
    }
    refresh = read(root / "refresh.json")
    repeated = read(root / "independent/refresh.json")
    for k in ("mlp", "resnet"):
        r = refresh[k]
        assert (
            data["students"][k]["initial"] == r["initial"]
            and r["source"] == data["source"]
        )
        steps = r["updates"]
        assert repeated[k]["initial"] == r["initial"]
        for left, right in zip(steps, repeated[k]["updates"], strict=True):
            assert left["step"] == right["step"]
            assert left["post"] == right["post"] and left["error"] == right["error"]
        assert [s["step"] for s in steps] == [1, 2, 3]
        assert len({r["initial"], *(s["post"] for s in steps)}) == 4
        assert all(
            0 <= s["error"] < 1e-4 and 0 < s["refresh_s"] < math.inf for s in steps
        )
    report["refresh"] = refresh
    check = read(root / "update_check.json")
    for tag, directory in (("original", base), ("packed", root)):
        reference = read(directory / "resnet/train-512.json")
        for field in ("initial", "seed", "permutation", "batch", "kind", "source"):
            assert check[field] == reference[field], field
        for field in ("trace", "pay", "steps"):
            assert check[field] == reference["cuda"][field], field
        for field in ("loss", "post"):
            assert check[tag][field] == reference["trials"][1]["cuda"][field], field
    delta = check["difference"]
    assert all(0 <= v < math.inf for v in delta.values())
    assert max(delta["logp_max"], delta["value_max"], delta["loss0"]) < 1e-4
    assert delta["parameter_rmse"] <= delta["parameter_max"]
    report["resnet_512"] = delta
    return report


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path)
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    report = audit(args.data, args.base)
    rows = []
    for z in report["results"]:
        print(z["model"], z["tables"], *(f"{k}={z[k]['ratio']:.4f}" for k in METRICS))
        record = {}
        for name, val in z.items():
            if isinstance(val, dict):
                record.update({name + "_" + k: v for k, v in val.items()})
            else:
                record[name] = val
        rows.append(record)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
