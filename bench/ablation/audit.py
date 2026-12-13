"""Offline numeric and comparability checks for the December CUDA ablation."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/ablation-2026-12-13"
RULE_ARMS = ("full", "general_agari", "enumerate_waits", "chunk_1", "chunk_8", "chunk_64")
PPO_ARMS = (
    "full",
    "repeat_full",
    "general_agari",
    "enumerate_waits",
    "split_relu",
    "split_backward",
    "split_score",
    "no_cache",
    "no_rollout_graph",
    "no_update_graph",
)
CLOCKS = ("collect_s", "update_s", "total_s")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values):
    vals = list(values)
    assert vals and all(math.isfinite(x) for x in vals)
    return dict(median=median(vals), low=min(vals), high=max(vals))


def positive(*values):
    assert all(math.isfinite(x) and x > 0 for x in values)


def impact(values, baseline):
    assert len(values) == len(baseline)
    positive(*values, *baseline)
    return describe(100 * (x / b - 1) for x, b in zip(values, baseline))


def digest(s):
    assert len(s) == 64 and all(x in "0123456789abcdef" for x in s)
    return s


def check_rules(raw, reference):
    assert "RTX PRO 6000" in raw["device"]
    hashes = {
        Path(x.split()[1]).name: x.split()[0]
        for x in (reference / "inputs.sha256").read_text().splitlines()
    }
    assert sorted(c["file"] for c in raw["cases"]) == [
        "mixed-4096.npz",
        "rule-4096.npz",
        "rule-512.npz",
    ]
    out = {}
    for c in raw["cases"]:
        name = c["file"]
        ref = read(reference / (Path(name).stem + ".json"))
        expected = read(reference / "gpu" / (Path(name).stem + ".json"))
        assert c["sha256"] == hashes[name]
        assert (c["decisions"], c["width"], c["n"], c["seed"], c["hands"]) == (
            ref["steps"],
            ref["ticks"],
            ref["n"],
            ref["seed"],
            ref["hands"],
        )
        assert c["reasons"] == expected["reasons"]
        checks = c["checks"]
        assert set(checks) == set(RULE_ARMS[:3])
        s = digest(checks["full"]["stats"])
        assert all(x["mismatches"] == 0 and x["stats"] == s for x in checks.values())
        grouped = defaultdict(dict)
        for x in c["runs"]:
            a = x["arm"]
            assert x["stats"] == s
            chunk = int(a.split("_")[1]) if a.startswith("chunk_") else c["width"]
            assert x["launches"] == math.ceil(c["width"] / chunk)
            positive(x["seconds"], x["ms"])
            assert x["trial"] not in grouped[a]
            grouped[a][x["trial"]] = x["seconds"]
        assert set(grouped) == set(RULE_ARMS)
        perf = {}
        for a in RULE_ARMS:
            assert sorted(grouped[a]) == list(range(6))
            times = [grouped[a][i] for i in range(6)]
            perf[a] = dict(
                ms=1000 * median(times),
                dps=c["decisions"] / median(times),
                overhead_pct=impact(times, [grouped["full"][i] for i in range(6)]),
            )
        out[Path(name).stem] = dict(
            perf=perf,
            steps=c["decisions"],
            hands=c["hands"],
            win_fraction=sum(c["reasons"][1:3]) / c["hands"],
        )
    return out


def check_ppo(raw, n, *, residual=False):
    arms = PPO_ARMS + (("no_persistent",) if n == 512 else ())
    if residual:
        arms = ("full", "split_residual")
    assert raw["complete"] and raw["n"] == n and raw["arms"] == list(arms)
    assert raw["rules"] == "mahjax_red_4p" and raw["blocks"] == 16 and raw["sm"] == [12, 0]
    assert raw["minibatch"] == {512: 1024, 4096: 7168}[n] and raw["rounds"] == 5
    assert [x["arm"] for x in raw["warmup"]] == list(arms)
    assert raw["warmup"][0]["state"] == digest(raw["initial"])
    grouped = defaultdict(list)
    for x in raw["runs"]:
        positive(*(x[k] for k in CLOCKS), x["collect_ms"], x["update_ms"])
        assert math.isclose(x["collect_s"] + x["update_s"], x["total_s"])
        assert x["steps"] == 2 * math.ceil(x["decisions"] / raw["minibatch"])
        assert x["drift"] <= 1e-4 and math.isfinite(x["loss"])
        assert not x["different_fields"], (x["seed"], x["arm"], x["different_fields"])
        assert x["weight_max_diff"] == x["weight_rel_l2"] == 0
        for key in ("weights", "post", "trace"):
            digest(x[key])
        grouped[x["seed"]].append(x)
    assert sorted(grouped) == list(range(97100, 97105))
    for rows in grouped.values():
        assert sorted(x["arm"] for x in rows) == sorted(arms)
        for key in ("steps", "width", "hands", "ticks", "decisions", "trace", "weights", "post"):
            assert len({x[key] for x in rows}) == 1, (key, rows[0]["seed"])
    assert len({group[0]["trace"] for group in grouped.values()}) == 5
    ref = [x for x in raw["runs"] if x["arm"] == "full"]
    perf = {}
    for arm in arms:
        rows = [x for x in raw["runs"] if x["arm"] == arm]
        assert [x["seed"] for x in rows] == [x["seed"] for x in ref]
        perf[arm] = dict(
            dps=describe(x["decisions"] / x["total_s"] for x in rows),
            sec={k: median(x[k] for x in rows) for k in CLOCKS},
            overhead_pct={k: impact([x[k] for x in rows], [x[k] for x in ref]) for k in CLOCKS},
        )
    return dict(
        arms=perf,
        steps=sum(x["decisions"] for x in ref),
        max_drift=max(x["drift"] for x in raw["runs"]),
        pairs=len(raw["runs"]) - 5,
    )


def check_kernels(data):
    assert data["complete"] and data["repeat"] == 9 and data["loops"] == 80
    assert [m["n"] for m in data["measurements"]] == [1024, 7168]
    result = {}
    for m in data["measurements"]:
        out = {}
        assert set(m["groups"]) == {"conv", "dx", "dw", "score", "decode", "cache_build"}
        expected = {
            "conv": {"full", "split_relu", "split_epilogue", "cudnn"},
            "dx": {"full", "split_backward"},
            "dw": {"full", "cudnn"}
            | {f"split_{s}" for s in (256, 512, 1024, 2048) if s != m["split"]},
            "score": {"full", "split_score", "torch"},
            "decode": {"full", "no_cache"},
            "cache_build": {"full"},
        }
        for key, arms in m["groups"].items():
            assert set(arms) == expected[key]
            ref = arms["full"]["us"]
            out[key] = {}
            for arm, x in arms.items():
                assert len(x["us"]) == data["repeat"]
                positive(*x["us"])
                assert math.isfinite(x["rel_l2"]) and math.isfinite(x["max_abs"])
                assert 0 <= x["unequal"] <= x["elements"]
                if arm in ("full", "split_relu", "split_backward", "split_score", "no_cache"):
                    assert x["unequal"] == 0, (key, arm)
                out[key][arm] = dict(
                    us=median(x["us"]),
                    overhead_pct=impact(x["us"], ref),
                    unequal=x["unequal"],
                    rel_l2=x["rel_l2"],
                    max_abs=x["max_abs"],
                )
        result[str(m["n"])] = out
    return result


def check_phases(data):
    out = {}
    for row in data["measurements"]:
        assert row["drift"] <= 1e-4
        tags = ("gather_us", "gradient_us", "adam_us")
        for k in tags:
            assert len(row[k]) == 48
            positive(*row[k])
        result = {k: median(row[k]) for k in tags}
        us = row["profiler"]["kernel_us"]
        conv = ("_conv", "_input_grad", "_weight_grad", "_reduce_grad")
        if us:
            positive(*us.values())
            result["conv_share"] = sum(us[k] for k in conv) / sum(us.values())
            result["weight_share"] = (us["_weight_grad"] + us["_reduce_grad"]) / sum(us.values())
            result["input_share"] = us["_input_grad"] / sum(us.values())
        out[str(row["n"])] = result
    assert sorted(out) == ["1024", "7168"]
    return out


def check_rounding(raw, probe):
    assert raw["complete"] and raw["arms"] == ["full", "split_forward"]
    a, b = raw["runs"]
    assert a["seed"] == b["seed"] == 95500 and a["trace"] == b["trace"]
    assert not a["different_fields"] and not b["different_fields"]
    assert probe["initial"] == raw["initial"] and probe["trace"] == a["trace"]
    batches = probe["batches"]
    assert [r["index"] for r in batches] == list(range(16))
    assert all(x["checked_layers"] == 33 for x in batches)
    changes = [v for x in batches for v in x["different_layers"]]
    assert all(x["relu_only"] == 0 for x in changes)
    return dict(
        changed_layers=sorted({c["layer"] for c in changes}),
        differing_outputs=sum(c["separate"]["different"] for c in changes),
        changed_gates=sum(c["separate"]["gate_changed"] for c in changes),
        activation_max_abs=max((c["separate"]["max_abs"] for c in changes), default=0.0),
        gradient_max_rel_l2=max(c["gradient"]["rel_l2"] for c in batches),
        same_optimizer_and_weights=a["post"] == b["post"],
        same_weights=a["weights"] == b["weights"],
        max_abs=b["weight_max_diff"],
        rel_l2=b["weight_rel_l2"],
    )


def audit(root):
    for n in (512, 4096):
        primary, follow = [read(root / f"{prefix}-{n}.json") for prefix in ("ppo", "residual")]
        assert primary["initial"] == follow["initial"]

        def controls(run):
            return {x["seed"]: (x["post"], x["trace"]) for x in run["runs"] if x["arm"] == "full"}

        assert controls(primary) == controls(follow)
    return dict(
        rules=check_rules(read(root / "rules.json"), ROOT / "bench/results/workloads-2026-12-12"),
        ppo={str(n): check_ppo(read(root / f"ppo-{n}.json"), n) for n in (512, 4096)},
        kernels=check_kernels(read(root / "kernels.json")),
        phases=check_phases(read(root / "phases.json")),
        rounding=check_rounding(read(root / "rounding.json"), read(root / "diagnose.json")),
        residual={
            str(n): check_ppo(read(root / f"residual-{n}.json"), n, residual=True)
            for n in (512, 4096)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    summary = audit(args.root)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for n, d in summary["ppo"].items():
        print(n, "paired checks", d["pairs"], "max drift", d["max_drift"])
        for name, item in d["arms"].items():
            print(name, *(round(item["overhead_pct"][k]["median"], 3) for k in CLOCKS))
    for n, d in summary["residual"].items():
        print(n, "split_residual", d["arms"]["split_residual"]["overhead_pct"]["total_s"])
    print("Rounding diagnostic", summary["rounding"])
