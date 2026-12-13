"""Verify pairing and recompute deep-policy rates without a GPU or private logs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "bench/results/deep-2026-12-13"
REF = ROOT / "bench/results/tenhou-policy-2026-12-13"
KINDS = ("resnet", "transformer")
SIZES = (512, 4096, 8192)


def read(path):
    if path.name == "live-512.json" and not path.is_file():
        matches = list(path.parent.glob("live-512-*.json"))
        if len(matches) != 1:
            raise ValueError("Expected one 512-table continuation per model")
        path = matches[0]
    return json.loads(path.read_text())


def stats(values):
    assert values and all(math.isfinite(t) and t > 0 for t in values)
    return dict(median=median(values), low=min(values), high=max(values))


def compare(left, right):
    # Input is time per useful decision. Ratios >1 favor RiichiForge.
    cuda = stats([1 / t for t in left])
    jax = stats([1 / t for t in right])
    ratios = stats([b / a for a, b in zip(left, right, strict=True)])
    return dict(
        cuda=cuda["median"], jax=jax["median"], rate=ratios["median"], interval=ratios
    )


def check_score(data, ref):
    n = data["batch"]
    assert data["unique_games"] == min(20000, n * 5) == ref["unique_games"]
    f = data["standalone"]
    assert f["calls"] == 256 and 0 <= f["max_error"] < 1e-4
    assert f["input_sha256"] == ref["standalone"]["input_sha256"]
    a, b = f["torch"], f["jax"]
    assert len(a["seconds"]) == len(b["seconds"]) == 5
    fw = compare(
        [t / (256 * n) for t in a["seconds"]], [t / (256 * n) for t in b["seconds"]]
    )
    for name, record in (("cuda", a), ("jax", b)):
        xs = sorted(record["latency_s"])
        assert len(xs) == 256
        stats(xs)
        fw[name + "_us"] = [1e6 * median(xs), 1e6 * xs[math.ceil(0.95 * len(xs)) - 1]]
    rows = data["measurements"]
    assert len(rows) == 5
    for row, prior in zip(rows, ref["measurements"], strict=True):
        for key in (
            "input",
            "expected",
            "action_tape",
            "games",
            "ticks",
            "steps",
            "hands",
            "wins",
        ):
            assert row[key] == prior[key]
        assert (
            row["games"] == n and n <= row["hands"] <= row["steps"] <= n * row["ticks"]
        )
        assert (
            row["cuda"]["report"]
            == row["mahjax_jax"]["report"]
            == prior["cuda"]["report"]
        )
        assert abs(row["cuda"]["nll"] - row["mahjax_jax"]["nll"]) < 1e-4
        for k in ("cuda", "mahjax_jax"):
            assert 0 <= row[k]["score_error"] < 0.01
    steps = sum(r["steps"] for r in rows)
    times = [
        [r[k]["seconds"] / r["steps"] for r in rows] for k in ("cuda", "mahjax_jax")
    ]
    score = compare(*times)
    # Match the pooled rate used for the prior MLP inference experiments.
    for key, arm in (("cuda", "cuda"), ("jax", "mahjax_jax")):
        score[key] = steps / sum(r[arm]["seconds"] for r in rows)
    score["rate"] = score["cuda"] / score["jax"]
    score["win_rate"] = sum(r["wins"] for r in rows) / sum(r["hands"] for r in rows)
    return fw, score


def gradients(cases):
    assert [v["n"] for v in cases] == [17, 8192]
    for row in cases:
        assert all(
            0 <= row[key] < 1.0e-4
            for key in ("loss_error", "relative_grad", "max_weight_error")
        )


def check_train(data):
    trials = data["trials"]
    assert len(trials) == data["repeat"] + 1 == 6
    assert data["seed"] == 79231 and len(bytes.fromhex(data["permutation"])) == 32
    gradients(data["autograd"])
    n = data["batch"]
    assert 0 <= data["matching_games"] <= data["matching_pay"] <= n
    for key, num in (("trace", "matching_games"), ("pay", "matching_pay")):
        assert (data["cuda"][key] == data["jax"][key]) == (data[num] == n)
    for name in ("cuda", "jax"):
        a = data[name]
        assert (
            n <= a["hands"] <= a["steps"] <= n * data["ticks"]
            and 0 < a["wins"] <= a["hands"]
        )
        for r in trials:
            arm = r[name]
            assert arm["steps"] == a["steps"] and arm[
                "optimizer_steps"
            ] == 2 * math.ceil(a["steps"] / 8192)
            assert 0 <= arm["logp_error"] < 1e-4 and arm["post"] != data["initial"]
            for field in ("post", "loss"):
                assert len(bytes.fromhex(arm[field])) == 32
            stats([arm["collect_s"], arm["learn_s"]])
    for r in trials:
        shared = r["shared"]
        assert (
            0 <= shared["logp_error"] < 1e-4 and 0 <= shared["first_loss_error"] < 1e-4
        )
        assert all(
            0 <= shared[k] < math.inf
            for k in ("max_loss_error", "max_weight_error", "weight_rmse")
        )
        assert shared["weight_rmse"] <= shared["max_weight_error"]
    rows = trials[1:]
    count = data["cuda"]["steps"]
    learn = compare(
        [r["cuda"]["learn_s"] / count for r in rows],
        [r["shared"]["jax_s"] / count for r in rows],
    )
    e2e = compare(
        *[
            [(r[k]["collect_s"] + r[k]["learn_s"]) / data[k]["steps"] for r in rows]
            for k in ("cuda", "jax")
        ]
    )
    for k in ("cuda", "jax"):
        e2e[k + "_collect_s"] = median(r[k]["collect_s"] for r in rows)
        e2e[k + "_learn_s"] = median(r[k]["learn_s"] for r in rows)
        e2e[k + "_win"] = data[k]["wins"] / data[k]["hands"]
    quality = dict(
        matched=data["matching_games"],
        same_pay=data["matching_pay"],
        post_counts={
            key: len(set(r[key]["post"] for r in rows))
            for key in ("cuda", "jax", "shared")
        },
        max_first_loss_error=max(r["shared"]["first_loss_error"] for r in rows),
        max_rmse=max(r["shared"]["weight_rmse"] for r in rows),
        max_grad_error=max(r["relative_grad"] for r in data["autograd"]),
        max_repeat=max(
            r[k].get("repeat_max", 0.0)
            for r in trials
            for k in ("cuda", "jax", "shared")
        ),
    )
    if all("repeat_max" not in r["cuda"] for r in rows):
        assert max(quality["post_counts"].values()) == 1
    return learn, e2e, quality


def check_tune(d, control):
    for k in ("kind", "batch", "initial", "scale", "permutation"):
        assert d[k] == control[k]
    assert (
        d["trace"] == control["cuda"]["trace"]
        and d["steps"] == control["cuda"]["steps"]
    )
    assert [r["n"] for r in d["tests"]] == [1, 17, 8192]
    assert all(
        0 <= r["out"] < 1.0e-4 and 0 <= r["relative_grad"] < 1.0e-4 for r in d["tests"]
    )
    gradients(d["autograd"])
    assert len(d["runs"]) == 6
    result = {}
    for metric in ("forward_s", "learn_s"):
        times = [[r[k][metric] for r in d["runs"][1:]] for k in ("standard", "special")]
        result[metric] = dict(
            standard=stats(times[0]),
            special=stats(times[1]),
            speedup=stats([a / b for a, b in zip(*times)]),
        )
    for r in d["runs"]:
        assert abs(r["special"]["first_loss"] - r["standard"]["first_loss"]) < 1.0e-4
        assert 0 <= r["param_rmse"] <= r["param_max"] < math.inf
        assert all(0 <= r[k]["max_drift"] < 1e-4 for k in ("standard", "special"))
    return result


def check_special(base, special):
    assert special["specialized_learning"]
    for k in (
        "kind",
        "batch",
        "params",
        "seed",
        "initial",
        "scale",
        "cuda",
        "jax",
        "ticks",
        "permutation",
        "matching_games",
        "matching_pay",
        "mahjax",
        "device",
        "torch",
    ):
        assert special[k] == base[k], k
    assert special["versions"] == {"cuda": "12.8", "jax": "0.7.2"}
    return check_train(special)


def check_live(d, ref):
    for key in ("kind", "initial", "scale", "batch", "device", "mahjax"):
        assert d[key] == ref[key]
    assert len(d["runs"]) == 6
    step = 0
    for i, r in enumerate(d["runs"]):
        assert r["seed"] == 92701 + i
        assert d["batch"] <= sum(r["hist"]) <= r["count"] <= r["ticks"] * d["batch"]
        assert r["steps"] == 2 * math.ceil(r["count"] / 8192)
        step += r["steps"]
        assert step == r["adam_step"]
        assert all(0 <= r[k] < 1e-4 for k in ("first_loss_error", "drift", "jax_drift"))
        stats([r[k] for k in ("collect_s", "setup_s", "cuda_s", "jax_s")])
    assert len({r["post"] for r in d["runs"]}) == 6
    rows = d["runs"][1:]

    def total(key):
        return sum(r[key] for r in rows)

    return dict(
        count=total("count"),
        win_rate=sum(sum(r["hist"][1:3]) for r in rows)
        / sum(sum(r["hist"]) for r in rows),
        cuda=total("count") / total("cuda_s"),
        jax=total("count") / total("jax_s"),
        speedup=total("jax_s") / total("cuda_s"),
        online=total("count")
        / (total("cuda_s") + total("setup_s") + total("collect_s")),
    )


def audit(root=DATA):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report = {}
    for kind in KINDS:
        path = root / kind
        bc = read(path / "bc.json")
        assert (
            bc["train_obs"] == read(REF / "split.json")["train_obs"]
            and bc["prompts"] == 50151884
        )
        assert bc["params"] == {"resnet": 207960, "transformer": 209688}[kind]
        assert len(bc["epochs"]) == 3
        pilot = min(bc["pilot"], key=lambda r: abs(r["wins"] - 0.84))
        model = {}
        for n in SIZES:
            train = read(path / f"train-{n}.json")
            score = read(path / f"score-{n}.json")
            for record in (train, score):
                assert (
                    record["initial"] == pilot["initial"]
                    and record["scale"] == pilot["scale"]
                )
                assert record["kind"] == kind and record["batch"] == n
                assert record["mahjax"] == "0.3.4" and "PRO 6000" in record["device"]
            assert train["params"] == bc["params"] and score["jax"] == "0.7.2"
            fwd, replay = check_score(score, read(REF / f"inference-{n}.json"))
            old, old_end, old_quality = check_train(train)
            short = check_special(train, read(path / f"special-{n}.json"))
            if kind == "transformer":
                norm = read(path / f"norm-{n}.json")
                assert norm["split_norm"]
                learn, e2e, quality = check_special(train, norm)
            else:
                learn, e2e, quality = short
            model[str(n)] = dict(
                forward=fwd,
                replay=replay,
                learn=learn,
                e2e=e2e,
                quality=quality,
                short=dict(learn=short[0], e2e=short[1], quality=short[2]),
                standard=dict(learn=old, e2e=old_end, quality=old_quality),
            )
        model["tune"] = check_tune(
            read(path / "tune.json"), read(path / "train-512.json")
        )
        model["continuous"] = check_live(
            read(path / "live-512.json"), read(path / "train-512.json")
        )
        if kind == "resnet":
            trace = read(path / "trace_check.json")
            d = read(path / "train-8192.json")
            for k in ("cuda", "jax"):
                assert trace[k + "_trace"] == d[k]["trace"]
            assert trace["different_payoffs"] == 8192 - d["matching_pay"]
            assert len(trace["first"]) == 8192 - d["matching_games"]
        report[kind] = model
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = audit(args.root)
    for kind in KINDS:
        for n in SIZES:
            group = result[kind][str(n)]
            print(
                kind,
                n,
                *(
                    round(group[k]["rate"], 3)
                    for k in ("forward", "replay", "learn", "e2e")
                ),
            )
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
