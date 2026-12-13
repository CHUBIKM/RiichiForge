"""Check the paired work and recompute learner rates on CPU with the standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/learner-2026-12-13"
SIZES = (512, 4096, 8192)
ARMS = ("eager", "graph", "fused", "jax")


def read(p):
    if not p.exists():
        # Private runs keep the Slurm job suffix. Never silently pick a trial.
        matches = list(p.parent.glob(f"{p.stem}-[0-9]*.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one record for {p}, found {len(matches)}")
        p = matches[0]
    return json.loads(p.read_text())


def stat(xs):
    assert xs and all(math.isfinite(x) and x > 0 for x in xs)
    return dict(median=median(xs), low=min(xs), high=max(xs))


def digest(x):
    assert len(x) == 64 and len(bytes.fromhex(x)) == 32


def validate_header(info, ref, n):
    assert info["batch"] == n and info["scale"] == 2
    for k in ("device", "jax", "torch", "mahjax", "cuda"):
        assert info[k] == ref[k]


def fixed(d, ref, n):
    info = d["info"]
    work = info["work"]
    validate_header(info, ref, n)
    assert info["seed"] == work["seed"] == ref["seed"] and work["batch"] == n
    for key in ("steps", "ticks", "initial", "reasons"):
        assert work[key] == ref[key]
    for key in ("trace", "pay"):
        assert work[key] == ref["measurements"][1]["cuda"][key]
    digest(info["perm"])
    count = work["steps"]
    assert len(d["runs"]) == 8
    for i, row in enumerate(d["runs"]):
        assert set(row) == set(ARMS)
        for key in ARMS:
            r = row[key]
            assert 0 < r["seconds"] < math.inf
            assert r["updates"] == 2 * math.ceil(count / 8192)
            assert 0 <= r["drift"] < 1e-4 and 0 <= r["first_loss_error"] < 1e-4
            for field in ("loss_max_error", "weight_rmse", "weight_max_error"):
                assert math.isfinite(r[field]) and r[field] >= 0
            assert r["weight_rmse"] <= r["weight_max_error"]
            for field in ("post", "loss"):
                digest(r[field])
                assert r[field] == d["runs"][0][key][field]
            assert r["post"] != ref["initial"]
            if key != "jax":
                assert set(r["phases"]) == {"compact", "gae", "verify", "train"}
                stat(list(r["phases"].values()))
        for field in ("post", "loss"):
            assert row["eager"][field] == row["graph"][field]
    rows = d["runs"][1:]
    out = {"count": count, "optimizer_steps": rows[0]["fused"]["updates"]}
    for key in ARMS:
        times = [r[key]["seconds"] for r in rows]
        out[key] = dict(
            seconds=stat(times),
            dps=stat([count / s for s in times]),
            phases={
                p: median(r[key]["phases"][p] for r in rows)
                for p in rows[0][key]["phases"]
            },
            speedup=stat([r[key]["seconds"] / r["fused"]["seconds"] for r in rows]),
            max_weight_diff=rows[0][key]["weight_max_error"],
            rmse=rows[0][key]["weight_rmse"],
        )
    return out


def live(d, ref, n):
    validate_header(d, ref, n)
    assert d["initial"] == ref["initial"] and len(d["runs"]) == 6
    adam_step = 0
    for i, r in enumerate(d["runs"]):
        assert r["seed"] == 92701 + i and 0 < r["count"] <= n * r["ticks"]
        assert len(r["hist"]) == 10 and r["hist"][0] == 0
        assert n <= sum(r["hist"]) <= r["count"]
        assert r["steps"] == 2 * math.ceil(r["count"] / 8192)
        adam_step += r["steps"]
        assert r["adam_step"] == adam_step
        for k in ("drift", "jax_drift", "first_loss_error"):
            assert 0 <= r[k] < 1e-4
        for k in ("max_loss_error", "weight_rmse", "weight_max_error"):
            assert math.isfinite(r[k]) and r[k] >= 0
        digest(r["post"])
        digest(r["perms"])
        stat([r[k] for k in ("setup_s", "collect_s", "cuda_s", "jax_s")])
    for field in ("post", "perms"):
        assert len({r[field] for r in d["runs"]}) == 6
    rows = d["runs"][1:]

    def total(k):
        return sum(r[k] for r in rows)

    count = total("count")
    hands = sum(sum(r["hist"]) for r in rows)
    wins = sum(sum(r["hist"][1:3]) for r in rows)
    return dict(
        steps=count,
        hands=hands,
        wins=wins,
        rate=wins / hands,
        cuda=count / total("cuda_s"),
        jax=count / total("jax_s"),
        speedup=total("jax_s") / total("cuda_s"),
        paired=stat([r["jax_s"] / r["cuda_s"] for r in rows]),
        online=count / (total("collect_s") + total("setup_s") + total("cuda_s")),
        max_rmse=max(r["weight_rmse"] for r in rows),
        max_logp=max(max(r["drift"], r["jax_drift"]) for r in rows),
    )


def end_to_end(d, ref, n, base):
    validate_header(d, ref, n)
    assert d["learner"] == "fused" and d["permutation"] == base["info"]["perm"]
    assert len(d["measurements"]) == 6
    for key in ("initial", "steps", "ticks", "reasons", "seed"):
        assert d[key] == ref[key]
    for pair in d["measurements"]:
        for key in ("mahjax", "cuda"):
            r = pair[key]
            assert r["trace"] == base["info"]["work"]["trace"]
            assert r["pay"] == base["info"]["work"]["pay"]
            assert r["optimizer_steps"] == 2 * math.ceil(d["steps"] / 8192)
            assert 0 <= r["first_loss_error"] < 1e-4 and 0 <= r["logp_error"] < 1e-4
            stat([r["collect_s"], r["learn_s"]])
        assert pair["cuda"]["post"] == base["runs"][0]["fused"]["post"]
    rows = d["measurements"][1:]
    times = {
        name: [row[name]["learn_s"] + row[name]["collect_s"] for row in rows]
        for name in ("mahjax", "cuda")
    }
    return dict(
        cuda=median(d["steps"] / x for x in times["cuda"]),
        jax=median(d["steps"] / x for x in times["mahjax"]),
        speedup=stat([x / y for x, y in zip(times["mahjax"], times["cuda"])]),
    )


def audit(root=DEFAULT):
    if not __debug__:
        raise RuntimeError("Enable Python checks")
    checks = read(root / "checks.json")
    assert (
        checks["nonfinite_skipped"]
        and checks["stale_rejected"]
        and 0 <= checks["adam_max"] < 5e-6
    )
    assert [r["n"] for r in checks["cases"]] == [1, 17, 255, 256, 8191, 8192]
    for r in checks["cases"]:
        assert 0 <= r["loss_abs"] < 2e-5 and 0 <= r["gradient_relative"] < 2e-5
        assert 0 <= r["weight_max"] < 1e-4
    out = {}
    for n in SIZES:
        ref = read(
            ROOT / f"bench/results/tenhou-policy-2026-12-13/native_update-{n}.json"
        )
        base = read(root / f"learn-{n}.json")
        out[str(n)] = dict(
            fixed=fixed(base, ref, n),
            live=live(read(root / f"live-{n}.json"), ref, n),
            e2e=end_to_end(read(root / f"e2e-{n}.json"), ref, n, base),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = audit(args.root)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    for n, group in data.items():
        f = group["fixed"]
        print(
            n,
            "M decisions/s",
            *[round(f[k]["dps"]["median"] / 1e6, 3) for k in ARMS],
            "vs JAX",
            round(f["jax"]["speedup"]["median"], 3),
            "live",
            round(group["live"]["speedup"], 3),
            "end to end",
            round(group["e2e"]["speedup"]["median"], 3),
        )
