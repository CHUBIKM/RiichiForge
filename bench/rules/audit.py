"""Recompute paired rates from immutable Slurm output and reject partial comparisons."""

import argparse
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def rate(x):
    assert all(math.isfinite(v) and v > 0 for v in x["times"])
    value = x["steps"] / statistics.median(x["times"])
    assert math.isclose(value, x["actions_per_s"])
    return value


def audit(root, verify, pairs, train):
    result = dict(
        mahjax="18fe6c787d5b29934683bdd7a48b627e1ed02e2f",
        rules="mahjax_red_4p",
        round_mode="half",
        round_end="auto",
        jobs=dict(verify=verify, pairs=pairs, train=train),
        datasets=[],
    )
    checks = sorted((root / f"gpu-{verify}").glob("*.json"))
    assert checks and {x.name for x in checks} == {
        x.name for x in (root / f"cpu-{verify}").glob("*.json")
    }
    reasons = [0] * 10
    actions = [0] * 87
    for path in checks:
        jax, cpu, gpu = read(root / path.name), read(root / f"cpu-{verify}" / path.name), read(path)
        assert gpu["backend"] == "cuda" and cpu["backend"] == "cpu"
        for key in ("n", "steps", "hands", "expert"):
            assert jax[key] == gpu[key] == cpu[key]
        assert jax["version"] == "0.3.4"
        assert gpu["mismatches"] == cpu["mismatches"] == 0
        assert gpu["ranks_checked"] and cpu["ranks_checked"]
        assert gpu["actions"] == cpu["actions"] and sum(gpu["actions"]) == jax["steps"]
        assert gpu["reasons"] == cpu["reasons"] and sum(gpu["reasons"]) == jax["hands"]
        assert len(gpu["actions"]) == 87 and gpu["actions"][86] == 0
        actions = [a + b for a, b in zip(actions, gpu["actions"])]
        reasons = [a + b for a, b in zip(reasons, gpu["reasons"])]
        row = dict(
            file=path.name,
            **{k: jax[k] for k in ("n", "seed", "expert", "steps", "hands", "ticks")},
        )
        if not jax["expert"]:
            row.update(
                workers=cpu["workers"],
                jax=rate(jax),
                cpu=rate(cpu),
                cuda=rate(gpu),
                cuda_over_jax=rate(gpu) / rate(jax),
                times_s={k: v["times"] for k, v in (("jax", jax), ("cpu", cpu), ("cuda", gpu))},
            )
        result["datasets"].append(row)
    result.update(
        hanchans=sum(r["n"] for r in result["datasets"]),
        hands=sum(reasons),
        steps=sum(actions),
        reasons=reasons,
        actions=actions,
        mismatches=0,
    )
    result["paired_ppo"] = [audit_pair(root, pair) for pair in pairs]
    native = read(root / f"train-{train}.json")
    assert native["rules"] == result["rules"] and len(native["rows"]) >= 2
    rows = native["rows"][1:]
    assert all(not r["early_stop_kl"] and r["behavior_log_prob_max_error"] < 1e-4 for r in rows)
    assert math.isclose(
        native["steady"]["dps"],
        sum(r["decisions"] for r in rows) / sum(r["collect_s"] + r["update_s"] for r in rows),
    )
    result["native_ppo"] = native
    return result


def audit_pair(root, pair):
    run = read(root / f"pair-{pair}.json")
    assert len(run["updates"]) >= 2
    for update in run["updates"]:
        for key in ("n", "trace", "lanes", "pay", "post", "optimizer_steps", "ticks"):
            assert update["jax"][key] == update["cuda"][key], key
        for x in update.values():
            assert x["logp_error"] < 1e-4
    for name in ("jax", "cuda"):
        rows = [x[name] for x in run["updates"][1:]]
        total = sum(x["n"] for x in rows)
        collect = sum(x["collect_s"] for x in rows)
        learn = sum(x["learn_s"] for x in rows)
        assert math.isclose(total / (collect + learn), run[name]["dps"])
        assert math.isclose(total / collect, run[name]["rollout_dps"])
        run[name].update(collect_s=collect, learn_s=learn)
    run["cuda_over_jax"] = run["cuda"]["dps"] / run["jax"]["dps"]
    run["rollout_ratio"] = run["cuda"]["rollout_dps"] / run["jax"]["rollout_dps"]
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pair", action="append", type=int, required=True)
    for name in ("verify", "train"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.verify, args.pair, args.train)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["hanchans"], result["hands"], result["steps"], result["reasons"])
    for item in result["datasets"]:
        if not item["expert"]:
            print(*(item[k] for k in ("n", "jax", "cpu", "cuda", "cuda_over_jax")))
    for pair in result["paired_ppo"]:
        print(pair["batch"], pair["jax"], pair["cuda"], pair["cuda_over_jax"])
    print(result["native_ppo"]["steady"])
