"""Offline audit for the two synthetic teachers. Reads only their aggregate JSON."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "results/heuristic-2026-12-14"
KINDS = ("mlp", "resnet", "transformer")
SIZES = (512, 4096, 8192)
TEACHERS = {"efficient": "shanten_ukeire", "synthetic": "mahjax.rule_based_player"}
METRICS = ("inference", "rollout", "learner", "end_to_end")


def read(path):
    return json.loads(path.read_text())


def paired(counts, durations):
    """Median of five rates per arm, median and range of within-pair ratios."""
    assert len(durations) == 5
    assert all(math.isfinite(x) and x > 0 for row in durations for x in row)
    a, b = zip(*[(counts[0] / u, counts[1] / v) for u, v in durations])
    ratios = [x / y for x, y in zip(a, b)]
    return dict(
        cuda=median(a),
        jax=median(b),
        ratio=median(ratios),
        low=min(ratios),
        high=max(ratios),
    )


def teacher(folder):
    key = folder.name
    path = folder / "teacher.json"
    meta = read(path)
    assert meta["teacher"] == TEACHERS[key] and meta["rules"] == "red_4p/half/auto"
    if key == "efficient":
        expected = hashlib.sha256((HERE / "efficiency.cpp").read_bytes()).hexdigest()
        seed = 570010
    else:
        expected = "be7e59aa2ddba2253c3624988eede6ccc390c88fe46aed73ae6f2da6494308ea"
        assert meta["version"] == "0.3.4"
        seed = 458110
    return verify_folds(path, meta, expected, seed)


def verify_folds(path, meta, expected, seed):
    """Validate the synthetic origin, unique seeds and full-game split."""
    assert meta["teacher_sha256"] == expected
    folds = meta["shards"]
    assert [s["split"] for s in folds] == ["train"] * 5 + ["eval"]
    assert [s["seed"] for s in folds] == list(range(seed, seed + 6))
    for col in ("obs_sha", "labels_sha"):
        assert len({s[col] for s in folds}) == 6
    for s in folds:
        assert (
            s["games"] == 4096
            and 0 < s["wins"] <= s["hands"] < s["choices"] <= s["prompts"]
        )

    def total(items):
        d = {
            k: sum(s[k] for s in items)
            for k in ("games", "hands", "wins", "choices", "prompts")
        }
        d["rate"] = d["wins"] / d["hands"]
        return d

    return dict(
        train=total(folds[:5]),
        held_out=total(folds[5:]),
        all=total(folds),
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def clone(folder, data):
    m = read(folder / "bc.json")
    assert m["kind"] == folder.name and m["source"] == data["source"]
    assert (
        m["params"]
        == {"mlp": 120408, "resnet": 207960, "transformer": 209688}[folder.name]
    )
    assert 0 < m["eval"]["accuracy"] <= 1 and math.isfinite(m["eval"]["nll"])
    assert (
        m["prompts"] == data["train"]["choices"]
        and m["eval"]["choices"] == data["held_out"]["choices"]
    )
    assert (
        m["random_init"] != m["post"] and m["epochs"][0]["nll"] > m["epochs"][-1]["nll"]
    )
    assert [r["scale"] for r in m["pilot"]] == [1, 1.5, 2, 3, 4]
    for r in m["pilot"]:
        assert r["wins"] == sum(r["hist"][1:3]) / sum(r["hist"])
    p = min(m["pilot"], key=lambda r: abs(r["wins"] - 0.84))
    assert p["scale"] == m["selected"]
    return dict(
        job=m["job"],
        scale=p["scale"],
        pilot=p["wins"],
        initial=p["initial"],
        random_init=m["random_init"],
        post=m["post"],
        epochs=len(m["epochs"]),
        accuracy=m["eval"]["accuracy"],
        params=m["params"],
    )


def measure(folder, n, bc, data, inputs):
    f = read(folder / f"infer-{n}.json")
    t = read(folder / f"train-{n}.json")
    for r in (f, t):
        assert (
            r["batch"] == n and r["kind"] == folder.name and r["scale"] == bc["scale"]
        )
        assert (
            r["params"] == bc["params"]
            and r["initial"] == bc["initial"]
            and r["bc"] == bc["post"]
        )
        assert r["source"] == data["source"] and len(r["trials"]) == 6
        assert r["mahjax"] == "0.3.4" and "RTX PRO 6000" in r["device"]
        assert r["torch"] == "2.8.0+cu128" and r["optax"] == "0.2.6"
    assert (
        t["versions"]
        == dict(jax=f["jax"], cuda=f["cuda"])
        == {"jax": "0.7.2", "cuda": "12.8"}
    )
    assert f["calls"] == 256 and f["calls"] * n <= data["held_out"]["prompts"]
    assert f["input_sha256"] == inputs.setdefault(n, f["input_sha256"])
    assert 0 <= f["mean_error"] <= f["max_error"] < 1e-4
    assert t["seed"] == 79231 and t["repeat"] == 5
    assert t["fused_transformer"] == (folder.name == "transformer")
    assert t["specialized_learning"] == (folder.name != "mlp")
    assert [c["n"] for c in t["autograd"]] == [17, 8192]
    assert all(
        0 <= c[k] < 1e-4
        for c in t["autograd"]
        for k in ("relative_grad", "loss_error", "max_weight_error")
    )
    a, b = (t[k]["steps"] for k in ("cuda", "jax"))
    assert 0 < t["matching_games"] <= t["matching_pay"] <= n
    assert (t["cuda"]["trace"] == t["jax"]["trace"]) == (t["matching_games"] == n)
    assert (t["cuda"]["pay"] == t["jax"]["pay"]) == (t["matching_pay"] == n)
    if t["matching_games"] == n:
        assert t["cuda"] == t["jax"]
    for arm in ("cuda", "jax"):
        d = t[arm]
        assert 0 < d["wins"] <= d["hands"] < d["steps"] <= n * t["ticks"]
    for r in t["trials"]:
        for arm in ("cuda", "jax"):
            z = r[arm]
            for key in ("collect_s", "learn_s"):
                assert 0 < z[key] < math.inf
            assert z["steps"] == t[arm]["steps"]
            assert z["optimizer_steps"] == 2 * math.ceil(z["steps"] / 8192)
        for arm in ("cuda", "jax", "shared"):
            assert 0 <= r[arm]["logp_error"] < 1e-4
            assert math.isfinite(r[arm]["repeat_max"])
        assert 0 <= r["shared"]["first_loss_error"] < 1e-4
        assert 0 < r["shared"]["jax_s"] < math.inf
        assert (
            0
            <= r["shared"]["weight_rmse"]
            <= r["shared"]["max_weight_error"]
            < math.inf
        )
    rows = t["trials"][1:]

    def times(arm, field):
        return [z[arm][field] for z in rows]

    rollout = list(zip(times("cuda", "collect_s"), times("jax", "collect_s")))
    learn = list(zip(times("cuda", "learn_s"), times("shared", "jax_s")))
    full = [
        tuple(z[k]["collect_s"] + z[k]["learn_s"] for k in ("cuda", "jax"))
        for z in rows
    ]
    return dict(
        model=folder.name,
        tables=n,
        job=t["job"],
        infer_job=f["job"],
        cuda_decisions=a,
        jax_decisions=b,
        cuda_hands=t["cuda"]["hands"],
        jax_hands=t["jax"]["hands"],
        cuda_win=t["cuda"]["wins"] / t["cuda"]["hands"],
        jax_win=t["jax"]["wins"] / t["jax"]["hands"],
        matching_games=t["matching_games"],
        matching_pay=t["matching_pay"],
        output_error=f["max_error"],
        first_loss_error=max(times("shared", "first_loss_error")),
        weight_rmse=max(times("shared", "weight_rmse")),
        max_weight_error=max(times("shared", "max_weight_error")),
        inference=paired(
            (256 * n, 256 * n), [(z["cuda"], z["jax"]) for z in f["trials"][1:]]
        ),
        rollout=paired((a, b), rollout),
        learner=paired((a, a), learn),
        end_to_end=paired((a, b), full),
    )


def check_actions(folder, result):
    n = result["tables"]
    a = read(folder / f"actions-{n}.json")
    t = read(folder / f"train-{n}.json")
    assert a["initial"] == t["initial"] and a["seed"] == t["seed"]
    assert a["kind"] == folder.name and a["batch"] == n
    for tag in ("trace", "pay"):
        assert a[tag] == t["cuda"][tag]
    counts = a["action_counts"]
    assert len(counts) == 87 and all(type(x) is int and x >= 0 for x in counts)
    assert sum(counts) == result["cuda_decisions"]
    assert sum(a["hist"]) == result["cuda_hands"]
    assert sum(a["hist"][1:3]) == t["cuda"]["wins"]
    assert sum(counts[75:84]) == a["open_calls"] <= a["calls_offered"]
    assert sum(counts[73:75]) <= a["wins_offered"]
    return dict(
        open_calls=a["open_calls"],
        calls_offered=a["calls_offered"],
        wins_offered=a["wins_offered"],
        wins_taken=sum(counts[73:75]),
        riichi=counts[72],
        forced=a["forced"],
    )


def check_generalization(path, students):
    report = read(path)
    assert report["batch"] == 2048 and len(report["trials"]) == 15
    results = {}
    for kind in KINDS:
        rows = [r for r in report["trials"] if r["kind"] == kind]
        assert [r["noise"] for r in rows] == list(range(810002, 810012, 2))
        for r in rows:
            assert r["wall"] == r["noise"] + 1
            assert (
                r["initial"] == students[kind]["initial"]
                and r["scale"] == students[kind]["scale"]
            )
            assert r["wins"] == sum(r["hist"][1:3]) / sum(r["hist"])
        wins = sum(sum(r["hist"][1:3]) for r in rows)
        hands = sum(sum(r["hist"]) for r in rows)
        results[kind] = dict(
            games=report["batch"] * len(rows),
            wins=wins,
            hands=hands,
            rate=wins / hands,
            low=min(r["wins"] for r in rows),
            high=max(r["wins"] for r in rows),
        )
    return results


def audit(root=DEFAULT):
    out = {}
    initial = {}
    verified = read(root / "inputs.json")
    for cohort in TEACHERS:
        folder = root / cohort
        d = teacher(folder)
        d["students"] = {}
        d["results"] = []
        check = verified[cohort]
        assert check["source"] == d["source"]
        assert (
            len(check["actions"]) == 87 and sum(check["actions"]) == d["all"]["prompts"]
        )
        if cohort == "efficient":
            assert check["regenerated"] and not any(check["actions"][75:84])
        inputs = {int(n): value for n, value in check["inputs"].items()}
        assert set(inputs) == set(SIZES)
        for kind in KINDS:
            bc = clone(folder / kind, d)
            assert bc["random_init"] == initial.setdefault(kind, bc["random_init"])
            d["students"][kind] = bc
            for n in SIZES if cohort == "efficient" else (8192,):
                result = measure(folder / kind, n, bc, d, inputs)
                if n == 8192:
                    result.update(check_actions(folder / kind, result))
                d["results"].append(result)
        if cohort == "efficient":
            d["confirmation"] = check_generalization(
                folder / "confirm.json", d["students"]
            )
        out[cohort] = d
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    p.add_argument("--out", type=Path)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    data = audit(a.folder)
    rows = []
    for cohort, d in data.items():
        for r in d["results"]:
            print(
                cohort,
                r["model"],
                r["tables"],
                f"{r['cuda_win']:.2%}",
                *(f"{m}={r[m]['ratio']:.3f}" for m in METRICS),
            )
            row = dict(
                cohort=cohort, **{k: v for k, v in r.items() if k not in METRICS}
            )
            for name in METRICS:
                row.update({f"{name}_{k}": v for k, v in r[name].items()})
            rows.append(row)
    if a.out:
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if a.csv:
        with a.csv.open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
            )
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
