"""Recompute paired Tenhou rates from public per-batch timing records. Python 3.10+."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/tenhou-speed-2026-12-13"
BASE = ROOT / "bench/results/tenhou-2026-12-13"
BACKENDS = ("mahjax", "cpu", "cuda")
WIDTH = 16384
N = 100000
STEPS = 65867380
HANDS = 1073054
TRIALS = 5
SIZES = (512, 2048, 4096, 8192, 16384, 24576, 32768, 40960, 49152, 50000, 57344, 65536)


def read(path):
    return json.loads(path.read_text())


def stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def ratio(a, b):
    return stats([x / y for x, y in zip(a, b, strict=True)])


def validate_batch(r):
    assert math.isfinite(r["seconds"]) and r["seconds"] > 0
    assert 0 < r["n"] <= r["hands"] <= r["prompts"]
    for key in ("result", "batch"):
        assert len(r[key]) == 64 and len(bytes.fromhex(r[key])) == 32


def check_runs(runs, repeat, inputs):
    ref = None
    for name, run in runs.items():
        info = run["info"]
        assert info["backend"] == name and info["repeat"] == repeat
        assert (
            info["inputs"] == inputs
            and info["width"] == WIDTH
            and info["seed"] == 20261213
        )
        assert len(info["hardware"]) == 1 and "RTX PRO 6000" in info["hardware"][0]
        if name == "cpu":
            assert info["workers"] == 16
        elif name == "cuda":
            assert info["threads"] == 64
        else:
            assert info["mahjax"] == "0.3.4"
        rows = run["batches"]
        signature = []
        for row in rows:
            validate_batch(row)
            assert row["longest"] * row["n"] >= row["prompts"]
            signature.append({k: v for k, v in row.items() if k != "seconds"})
        if ref is None:
            ref = signature
        assert ref == signature, (
            "different walls, actions, batch order or terminal outputs"
        )
        expected = []
        for i in range(repeat):
            expected.extend((i, "scale", 0, k) for k in (512, 4096))
            order = ("sorted", "random") if i % 2 else ("random", "sorted")
            for mode in order:
                expected.extend(
                    (i, mode, k, min(N - k, WIDTH)) for k in range(0, N, WIDTH)
                )
                group = [r for r in rows if r["trial"] == i and r["order"] == mode]
                assert sum(r["prompts"] for r in group) == STEPS
                assert sum(r["hands"] for r in group) == HANDS
                if mode == "sorted":
                    longest = [r["longest"] for r in group]
                    assert longest == sorted(longest)
        assert expected == [(r["trial"], r["order"], r["offset"], r["n"]) for r in rows]
        assert len({r["batch"] for r in rows if r["order"] == "random"}) == 7 * repeat
    return ref


def seconds(rows, mode, count):
    return [
        sum(r["seconds"] for r in rows if r["trial"] == i and r["order"] == mode)
        for i in range(count)
    ]


def summarize(runs, repeat):
    out = {}
    for order in ("random", "sorted"):
        times = {
            name: seconds(run["batches"], order, repeat) for name, run in runs.items()
        }
        data = {}
        for name, v in times.items():
            group = [r for r in runs[name]["batches"] if r["order"] == order]
            full = sorted(r["seconds"] for r in group if r["n"] == WIDTH)
            data[name] = {
                "seconds": stats(v),
                "decisions_s": stats([STEPS / t for t in v]),
                "matches_s": stats([N / t for t in v]),
                "cuda_speedup": ratio(v, times["cuda"]),
                "batch_p50_s": median(full),
                "batch_p95_s": full[math.ceil(len(full) * 0.95) - 1],
            }
        slots = sum(r["n"] * r["longest"] for r in group)
        out[order] = dict(backends=data, dense_efficiency=STEPS * repeat / slots)
    out["sorting_speedup"] = {
        k: ratio(
            seconds(v["batches"], "random", repeat),
            seconds(v["batches"], "sorted", repeat),
        )
        for k, v in runs.items()
    }
    out["scale"] = {}
    for size in (512, 4096, WIDTH):
        series = {}
        for name, run in runs.items():
            rows = [
                r
                for r in run["batches"]
                if r["order"] in ("scale", "random")
                and r["n"] == size
                and r["offset"] == 0
            ]
            assert len(rows) == repeat
            series[name] = [r["prompts"] / r["seconds"] for r in rows]
        out["scale"][str(size)] = {
            k: dict(rate=stats(v), cuda_speedup=ratio(series["cuda"], v))
            for k, v in series.items()
        }
    return out


def capacity(run, base):
    assert run["info"]["inputs"] == base["info"]["inputs"]
    assert run["info"]["seed"] == base["info"]["seed"]
    rows = run["batches"]
    for row in rows:
        validate_batch(row)
    values = {}
    pairs = {}
    for n in SIZES:
        for block in (32, 64, 128) if n == 50000 else (64,):
            series = []
            for i in range(TRIALS):
                batch = [
                    r
                    for r in rows
                    if (r["trial"], r["n"], r["threads"]) == (i, n, block)
                ]
                assert [r["offset"] for r in batch] == (
                    [0, 50000] if n == 50000 else [0]
                )
                if n in (512, 4096, WIDTH):
                    x = next(
                        r
                        for r in base["batches"]
                        if r["trial"] == i
                        and r["offset"] == 0
                        and r["n"] == n
                        and r["order"] != "sorted"
                    )
                    assert (batch[0]["batch"], batch[0]["result"]) == (
                        x["batch"],
                        x["result"],
                    )
                for r in batch:
                    key = (n, i, r["offset"])
                    pair = (r["batch"], r["result"], r["hands"], r["prompts"])
                    assert pairs.setdefault(key, pair) == pair
                prompts = sum(r["prompts"] for r in batch)
                if n == 50000:
                    assert prompts == STEPS and sum(r["hands"] for r in batch) == HANDS
                series.append(prompts / sum(r["seconds"] for r in batch))
            values[f"{n}/{block}"] = stats(series)
    assert len(rows) == TRIALS * (len(SIZES) + 5)
    return values


def schedule(run, inputs):
    info = run["info"]
    assert (
        info["inputs"] == inputs and info["threads"] == 64 and info["seed"] == 20261213
    )
    rows = run["batches"]
    names = ["cap16384", "cap65536", "even2", "even3", "even4", "even7"]
    assert len(rows) == TRIALS * len(names)
    times = {name: [] for name in names}
    for i in range(TRIALS):
        trial = [r for r in rows if r["trial"] == i]
        assert sorted(r["split"] for r in trial) == names
        assert len({(r["batch"], r["result"]) for r in trial}) == 1
        for r in trial:
            assert (r["prompts"], r["hands"]) == (STEPS, HANDS)
            sizes, samples, name = r["sizes"], r["seconds"], r["split"]
            assert len(sizes) == len(samples) and sum(sizes) == N
            assert all(math.isfinite(x) and x > 0 for x in samples)
            if name.startswith("even"):
                assert len(sizes) == int(name[4:]) and max(sizes) - min(sizes) <= 1
            else:
                cap = int(name[3:])
                assert sizes == [cap] * (N // cap) + [N % cap]
            times[name].append(sum(samples))
    return {
        name: dict(
            seconds=stats(v),
            decisions_s=stats([STEPS / t for t in v]),
            speedup=ratio(times["cap16384"], v),
        )
        for name, v in times.items()
    }


def audit(root):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    control = read(BASE / "cpu.json")
    assert (control["passed"], control["hands"], control["prompts"]) == (
        N,
        HANDS,
        STEPS,
    )
    runs = {name: read(root / f"{name}.json") for name in BACKENDS}
    inputs = runs["cpu"]["info"]["inputs"]
    assert (inputs["cohort"], inputs["prompts"]) == (
        control["cohort_sha256"],
        control["prompt_sha256"],
    )
    refs = check_runs(runs, TRIALS, inputs)
    out = summarize(runs, TRIALS)
    extra = read(root / "capacity.json")
    out["capacity"] = capacity(extra, runs["cuda"])
    same = {name: read(root / "same" / f"{name}.json") for name in ("mahjax", "cuda")}
    assert len({s["info"]["job"] for s in (*same.values(), extra)}) == 1
    assert check_runs(same, 1, inputs) == [r for r in refs if r["trial"] == 0]
    out["same_gpu"] = summarize(same, 1)
    out["schedule"] = schedule(read(root / "schedule.json"), inputs)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = audit(args.root)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    for order in ("random", "sorted"):
        for name, data in report[order]["backends"].items():
            print(
                order,
                name,
                round(data["seconds"]["median"], 3),
                round(data["decisions_s"]["median"]),
                round(data["cuda_speedup"]["median"], 3),
            )
