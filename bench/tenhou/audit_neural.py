"""Recompute the Tenhou-initialized measurements offline, without CUDA or the private data."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/tenhou-policy-2026-12-13"
SIZES = (512, 4096, 8192)


def read(p):
    return json.loads(p.read_text())


def sample(xs):
    assert all(math.isfinite(x) and x > 0 for x in xs)
    return dict(median=median(xs), low=min(xs), high=max(xs))


def ratio(a, b):
    return sample([x / y for x, y in zip(a, b, strict=True)])


def header(x, n, initial):
    assert x["batch"] == n and x["initial"] == initial and x["scale"] == 2
    assert x["mahjax"] == "0.3.4" and x["jax"] == "0.7.2" and "PRO 6000" in x["device"]


def endings(hist):
    assert (
        len(hist) == 10
        and hist[0] == 0
        and all(isinstance(x, int) and x >= 0 for x in hist)
    )
    return sum(hist), hist[1] + hist[2]


def valid(r, count):
    assert r["optimizer_steps"] == 2 * math.ceil(count / 8192)
    assert 0 <= r["logp_error"] < 1e-4
    assert all(math.isfinite(r[k]) and r[k] > 0 for k in ("learn_s", "collect_s"))
    for k in ("post", "trace", "pay"):
        assert len(bytes.fromhex(r[k])) == 32


def continuous(data):
    n = data["batch"]
    rows = data["updates"]
    assert (
        len(rows) == 6
        and len({r["wall"] for r in rows}) == len({r["uniform"] for r in rows}) == 6
    )
    prev = data["initial"]
    for i, r in enumerate(rows):
        assert r["seed"] == data["seed"] + i
        a, b = r["cuda"], r["mahjax"]
        steps = a["steps"]
        hands, wins = endings(r["reasons"])
        assert n <= hands == a["hands"] and hands <= steps <= n * a["ticks"]
        for k in (
            "hands",
            "steps",
            "ticks",
            "trace",
            "lanes",
            "pay",
            "losses",
            "optimizer_steps",
            "post",
        ):
            assert a[k] == b[k], k
        assert a["post"] != prev
        prev = a["post"]
        for arm in (a, b):
            valid(arm, steps)
            assert math.isfinite(arm["mean_loss"])
    rows = rows[1:]
    hands, wins = map(sum, zip(*(endings(r["reasons"]) for r in rows)))
    steps = sum(r["cuda"]["steps"] for r in rows)
    info = dict(
        steps=steps,
        hands=hands,
        wins=wins,
        win_rate=wins / hands,
        optimizer_steps=sum(r["cuda"]["optimizer_steps"] for r in rows),
    )
    totals = {}
    for name in ("cuda", "mahjax"):
        gather = [r[name]["collect_s"] for r in rows]
        learn = [r[name]["learn_s"] for r in rows]
        totals[name] = [x + y for x, y in zip(gather, learn)]
        elapsed = sum(totals[name])
        info[name] = dict(
            collect_s=sum(gather),
            learn_s=sum(learn),
            total_s=elapsed,
            collect_dps=steps / sum(gather),
            learn_share=sum(learn) / elapsed,
            dps=steps / elapsed,
            by_update=sample(
                [r[name]["steps"] / s for r, s in zip(rows, totals[name])]
            ),
        )
    info["speedup"] = info["cuda"]["dps"] / info["mahjax"]["dps"]
    info["by_update"] = ratio(totals["mahjax"], totals["cuda"])
    return info


def native(data):
    rows = data["measurements"]
    steps = data["steps"]
    hands, wins = endings(data["reasons"])
    assert len(rows) == 6 and hands <= steps <= data["batch"] * data["ticks"]
    for r in rows:
        for name in ("cuda", "mahjax"):
            arm = r[name]
            valid(arm, steps)
            for key in ("trace", "pay"):
                assert arm[key] == rows[0]["cuda"][key]
            assert 0 <= arm["first_loss_error"] < 1e-4
            assert (
                math.isfinite(arm["weight_max_error"])
                and arm["post"] != data["initial"]
            )
    rows = rows[1:]
    info = dict(
        steps=steps,
        hands=hands,
        wins=wins,
        win_rate=wins / hands,
        parameter_delta=max(r["mahjax"]["weight_max_error"] for r in rows),
        first_loss_delta=max(r["mahjax"]["first_loss_error"] for r in rows),
    )
    times = {}
    for name in ("cuda", "mahjax"):
        collect = [r[name]["collect_s"] for r in rows]
        learn = [r[name]["learn_s"] for r in rows]
        times[name] = [x + y for x, y in zip(collect, learn)]
        info[name] = dict(
            collect_s=median(collect),
            learn_s=median(learn),
            dps=sample([steps / s for s in times[name]]),
        )
    info["speedup"] = ratio(times["mahjax"], times["cuda"])
    return info


def inference(data):
    f = data["standalone"]
    n = data["batch"]
    assert 0 <= f["max_error"] < 1e-4 and f["calls"] == 256
    info = {"forward": {}}
    for name in ("torch", "jax"):
        group = f[name]
        lat = sorted(group["latency_s"])
        assert (
            len(group["seconds"]) == 5
            and len(lat) == 256
            and all(math.isfinite(t) and t > 0 for t in lat)
        )
        info["forward"][name] = dict(
            dps=sample([n * f["calls"] / s for s in group["seconds"]]),
            p50_us=median(lat) * 1e6,
            p95_us=lat[math.ceil(0.95 * len(lat)) - 1] * 1e6,
        )
    rows = data["measurements"]
    assert len(rows) == 5 and len({r["input"] for r in rows}) == 5
    assert data["unique_games"] == min(5 * n, 20000)
    names = ("cuda", "mahjax_torch", "mahjax_jax")
    for r in rows:
        assert (
            r["games"] == n
            and 0 < r["wins"] <= r["hands"] <= r["steps"] <= r["ticks"] * n
        )
        assert len({r[k]["report"] for k in names}) == 1
        for k in names:
            assert 0 <= r[k]["score_error"] < 0.01 and math.isfinite(r[k]["nll"])
            assert abs(r[k]["nll"] - r["cuda"]["nll"]) < 1e-4
    steps = sum(r["steps"] for r in rows)
    hands = sum(r["hands"] for r in rows)
    wins = sum(r["wins"] for r in rows)
    info.update(
        steps=steps,
        hands=hands,
        wins=wins,
        win_rate=wins / hands,
        unique_games=data["unique_games"],
        max_score_error=max(r[k]["score_error"] for k in names for r in rows),
    )
    for k in names:
        times = [r[k]["seconds"] for r in rows]
        info[k] = dict(
            dps=steps / sum(times),
            by_batch=sample([r["steps"] / s for r, s in zip(rows, times)]),
            speedup=sum(times) / sum(r["cuda"]["seconds"] for r in rows),
            paired=ratio(times, [r["cuda"]["seconds"] for r in rows]),
        )
    return info


def audit(root):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    split = read(root / "split.json")
    bc = read(root / "bc.json")
    pilot = read(root / "pilot.json")
    control = read(ROOT / "bench/results/tenhou-2026-12-13/cpu.json")
    assert split["source"]["cohort"] == control["cohort_sha256"]
    assert split["train_games"] == 80000 and split["test_games"] == 20000
    assert split["train_rows"] + split["test_rows"] == control["prompts"]
    assert (
        split["test_wins"] <= split["test_hands"]
        and split["test_start"] + split["test_hands"] == control["hands"]
    )
    assert len(bc["epochs"]) == 8 and 0 < bc["training_prompts"] <= split["train_rows"]
    assert [r["scale"] for r in pilot] == [1, 2, 4, 8, 16]
    for r in pilot:
        hands, wins = endings(r["hist"])
        assert math.isclose(wins / hands, r["rate"])
    initial = read(root / "train_pair-512.json")["initial"]
    result = {}
    for n in SIZES:
        group = {}
        for label, check in (
            ("train_pair", continuous),
            ("native_update", native),
            ("inference", inference),
        ):
            record = read(root / f"{label}-{n}.json")
            header(record, n, initial)
            group[label] = check(record)
        result[str(n)] = group
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = audit(args.root)
    for n, group in report.items():
        a, b, c = (group[k] for k in ("inference", "train_pair", "native_update"))
        print(
            n,
            "real replay",
            round(a["cuda"]["dps"]),
            "PPO",
            round(b["cuda"]["dps"]),
            "win",
            round(b["win_rate"], 4),
            "vs common learner",
            round(b["speedup"], 3),
            "vs native JAX",
            round(c["speedup"]["median"], 3),
        )
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
