"""Check paired workloads and compute medians from the published trial records."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def interval(xs):
    return dict(median=median(xs), low=min(xs), high=max(xs))


def replay(root, policy, n):
    path = Path(f"{policy}-{n}.json")
    j = read(root / path)
    c = read(root / "cpu" / path)
    g = read(root / "gpu" / path)
    assert j["version"] == "0.3.4" and "RTX PRO 6000" in j["device"]
    seed = {"rule": 48111, "uniform": 48113, "mixed": 48115}[policy] + int(n == 4096)
    assert j["seed"] == seed and j["expert"] == (policy == "rule")
    assert j["n"] == n and j["workload"] == "replay" and j["policy"] == policy
    for key in ("seed", "steps", "hands", "n", "policy", "workload"):
        assert j[key] == g[key] == c[key]
    assert c["workers"] == 16 and c["backend"] == "cpu" and g["backend"] == "cuda"
    assert c["mismatches"] == g["mismatches"] == 0 and c["ranks_checked"] and g["ranks_checked"]
    assert c["reasons"] == g["reasons"] and sum(g["reasons"]) == j["hands"]
    assert c["actions"] == g["actions"] and sum(c["actions"]) == j["steps"]
    speeds = {}
    for key, r in (("mahjax", j), ("cpu", c), ("cuda", g)):
        times = r["times"]
        assert len(times) == 5 and all(t > 0 and math.isfinite(t) for t in times)
        speeds[key] = j["steps"] / median(times)
        assert math.isclose(speeds[key], r["actions_per_s"])
    assert math.isclose(g["ratio"], speeds["cuda"] / speeds["mahjax"])
    return dict(
        policy=policy,
        n=n,
        seed=j["seed"],
        hands=j["hands"],
        steps=j["steps"],
        tsumo_or_ron=sum(g["reasons"][1:3]) / j["hands"],
        exhaustive=g["reasons"][3] / j["hands"],
        triple_ron=g["reasons"][9],
        rates=speeds,
        ratio=g["ratio"],
    )


def check_trial(path, n, seed):
    d = read(path)
    assert d["batch"] == n and d["seed"] == seed and d["workers"] == 16 and d["complete"]
    assert d["torch"].startswith("2.8.0") and d["jax"] == "0.7.2"
    assert d["mahjax"] == "0.3.4" and "RTX PRO 6000" in d["device"]
    assert d["steps"] <= n * d["ticks"]
    backends = d["rollouts"]
    assert set(backends) == {"mahjax_torch", "mahjax_jax", "cpu_torch", "cuda_torch"}
    ref = backends["cuda_torch"][0]
    results = {}
    for name, rows in backends.items():
        assert len(rows) == 2
        for row in rows:
            assert row["trace"] == ref["trace"] and row["pay"] == ref["pay"]
            assert row["optimizer_steps"] == 2 * math.ceil(d["steps"] / 8192)
            assert row["logp_error"] < 1.0e-4 and row["first_loss_error"] < 1.0e-4
            assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("collect_s", "learn_s"))
            if name != "mahjax_jax":
                assert row["post"] == ref["post"]
        row = rows[1]
        results[name] = dict(
            rollout=d["steps"] / row["collect_s"],
            ppo=d["steps"] / (row["collect_s"] + row["learn_s"]),
            learning_s=row["learn_s"],
            collection_s=row["collect_s"],
        )
    assert all(rows[0]["post"] == rows[1]["post"] for rows in backends.values())
    return results, d


def online(root, n):
    trials = [
        check_trial(root / f"replica-{n}-{seed}.json", n, seed) for seed in range(68101, 68106)
    ]
    assert len({d["rollouts"]["cuda_torch"][0]["trace"] for _, d in trials}) == len(trials)
    rates = {}
    for name in trials[0][0]:
        rates[name] = {
            key: interval([x[name][key] for x, _ in trials])
            for key in ("ppo", "rollout", "learning_s", "collection_s")
        }
        rates[name]["paired_speedup"] = interval(
            [x["cuda_torch"]["ppo"] / x[name]["ppo"] for x, _ in trials]
        )
    return dict(
        batch=n,
        processes=len(trials),
        decisions=sum(d["steps"] for _, d in trials),
        slots=sum(d["ticks"] * n for _, d in trials),
        rates=rates,
        win_fraction=sum(sum(d["reasons"][1:3]) for _, d in trials)
        / sum(sum(d["reasons"]) for _, d in trials),
        first_loss_abs_max=max(
            row["first_loss_error"]
            for _, d in trials
            for rows in d["rollouts"].values()
            for row in rows
        ),
        post_cross_framework_abs_max=max(
            row["weight_max_error"]
            for _, d in trials
            for rows in d["rollouts"].values()
            for row in rows
        ),
    )


def check_service(root):
    data = read(root / "service.json")
    assert (
        data["complete"] and data["contract"]["rules"] == "mahjax_red_4p" and data["updates"] == 2
    )
    assert data["config"]["channels"] == 64 and data["config"]["blocks"] == 16
    rows = data["rows"]
    assert len(rows) == 8
    for n in (1, 32, 512, 4096):
        c, g = sorted([x for x in rows if x["batch"] == n], key=lambda x: x["backend"])
        assert (c["backend"], g["backend"]) == ("cpu", "cuda") and c["actions"] == g["actions"]
        assert c["complete_games"] == g["complete_games"]
        for x in [c, g]:
            assert math.isclose(x["decisions_per_s"], n * x["ticks"] / x["sustained_s"])
            for kind in ("actor", "step"):
                latency = x[kind]
                assert (
                    0 < latency["p50_us"] <= latency["p95_us"] <= latency["p99_us"]
                    and latency["samples"] == x["ticks"]
                )
    return rows


def audit(root):
    checks = [replay(root, p, n) for p in ("rule", "uniform", "mixed") for n in (512, 4096)]
    return dict(
        replay=checks,
        decisions=sum(x["steps"] for x in checks),
        hands=sum(x["hands"] for x in checks),
        online=[online(root, n) for n in (512, 4096)],
        service=check_service(root),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O")
    summary = audit(args.root)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        "Verified",
        summary["decisions"],
        "replayed decisions,",
        summary["hands"],
        "hands, 10 paired trials and 8 latency runs.",
    )
