"""Check state continuity, optimizer work, paired conditions and throughput offline."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import re
from statistics import median, pstdev, mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/continuous-2026-12-15"
SOURCE = HERE.parent / "results/open-bc-2026-12-14"
KINDS = ("resnet", "transformer")
BATCHES = (512, 4096, 8192)
BACKENDS = ("cuda", "jax")
RATES = {"base": 3e-4, "low": 3e-5}


def read(path):
    return json.loads(path.read_text())


def state_id(state):
    return tuple(state[k] for k in ("p", "m", "v", "step"))


def state_check(state):
    assert type(state["step"]) is int and 0 <= state["step"] < 2**24
    for f in ("p", "m", "v"):
        assert re.fullmatch("[a-f0-9]{64}", state[f])
        assert 0 <= state[f + "_norm"] < math.inf
        if state["step"] > 0:
            assert state[f + "_norm"] > 0
    assert state["p_norm"] > 0


def validate(raw, kind, n, lr):
    assert raw["kind"] == kind and raw["batch"] == n
    assert raw.get("lr", 3e-4) == lr and raw["scale"] == 1
    assert (
        raw["jax"] == "0.7.2" and raw["mahjax"] == "0.3.4" and raw["optax"] == "0.2.6"
    )
    assert "PRO 6000" in raw["device"] and raw["torch"] == "2.8.0+cu128"
    assert raw["compiled_once"] and raw["warmup_updates"] == 1
    assert (
        raw["horizon"] == 2048 and raw["capacity"] == n * 1024 and raw["seed"] == 93011
    )
    assert raw["rounds"] == (20 if n == 512 else 10)
    rows = raw["history"]
    assert len(rows) == raw["rounds"] + 1
    init = raw["initial_state"]
    state_check(init)
    assert (
        init["step"] == init["m_norm"] == init["v_norm"] == 0 and init["m"] == init["v"]
    )
    prior = dict.fromkeys(BACKENDS, init)
    for i, row in enumerate(rows):
        assert row["index"] == i and row["seed"] == raw["seed"] + i
        assert [k for k in row if k in BACKENDS] == list(
            BACKENDS[:: 1 if i % 2 == 0 else -1]
        )
        assert math.isfinite(row["shared_s"]) and row["shared_s"] > 0
        for side in BACKENDS:
            r = row[side]
            for v in r.values():
                if isinstance(v, float):
                    assert math.isfinite(v)
            old, new = r["before"], r["after"]
            assert old == {
                k: v for k, v in prior[side].items() if k != "relative_change"
            }
            state_check(new)
            assert all(old[k] != new[k] for k in ("p", "m", "v"))
            assert 0 < new["relative_change"] < math.inf
            assert (
                new["step"] - old["step"]
                == r["updates"]
                == 2 * math.ceil(r["decisions"] / 8192)
            )
            assert r.get("restored", False) == (i == raw["rounds"] // 2)
            assert r["ticks"] % 32 == 0 and 0 < r["ticks"] <= raw["horizon"]
            assert (
                n <= r["hands"] < r["decisions"] <= min(n * r["ticks"], raw["capacity"])
            )
            assert 0 < r["wins"] <= r["hands"]
            assert min(r["chi"], r["pon"], r["kan"]) > 0
            assert (
                0
                < r["open_seats"]
                <= min(4 * r["hands"], r["chi"] + r["pon"] + r["kan"])
            )
            assert 0 <= r["drift"] < 1e-4 and r["probe"] == 32768
            assert (
                0 <= r["clip_fraction"] <= 1
                and r["approx_kl"] >= -1e-6
                and 0 <= r["entropy"] <= math.log(87)
            )
            assert r["loss_max_abs"] >= abs(r["mean_loss"]) and r["value_rms"] >= 0
            stages = [r[k] for k in ("init_s", "collect_s", "order_s", "learn_s")]
            assert all(x >= 0 for x in stages) and min(stages[1:]) > 0
            assert math.isclose(
                sum(stages) + row["shared_s"], r["total_s"], abs_tol=1e-6
            )
            prior[side] = new
        if row["cuda"]["decisions"] == row["jax"]["decisions"]:
            assert row["cuda"]["permutation"] == row["jax"]["permutation"]
        assert row["cuda"]["after"]["p"] != row["jax"]["after"]["p"]
    return rows[1:]


def stats(rows):
    def total(k, part=rows):
        return sum(r[k] for r in part)

    def wins(part):
        return total("wins", part) / total("hands", part)

    def exposed(part):
        return total("open_seats", part) / (4 * total("hands", part))

    steps = total("decisions")
    rates = [r["decisions"] / r["total_s"] for r in rows]
    return dict(
        decisions=steps,
        hands=total("hands"),
        wins=total("wins"),
        open_seats=total("open_seats"),
        win=wins(rows),
        open=exposed(rows),
        first_win=wins(rows[:3]),
        last_win=wins(rows[-3:]),
        first_open=exposed(rows[:3]),
        last_open=exposed(rows[-3:]),
        min_win=min(wins([r]) for r in rows),
        last_step=rows[-1]["after"]["step"],
        updates=total("updates"),
        seconds=total("total_s"),
        learn_s=total("learn_s"),
        learner=steps / total("learn_s"),
        full=steps / total("total_s"),
        rate_cv=pstdev(rates) / mean(rates),
        min_rate=min(rates),
        max_rate=max(rates),
        mean_kl=mean(r["approx_kl"] for r in rows),
        max_kl=max(r["approx_kl"] for r in rows),
        clip_fraction=mean(r["clip_fraction"] for r in rows),
        max_drift=max(r["drift"] for r in rows),
        max_loss=max(r["loss_max_abs"] for r in rows),
        first_entropy=mean(r["entropy"] for r in rows[:3]),
        last_entropy=mean(r["entropy"] for r in rows[-3:]),
        max_change=max(r["after"]["relative_change"] for r in rows),
        max_value=max(r["value_rms"] for r in rows),
    )


def summarize(raw, k, n, lr):
    timed = validate(raw, k, n, lr)
    arms = {s: stats([r[s] for r in timed]) for s in BACKENDS}
    return dict(
        kind=k,
        n=n,
        lr=lr,
        job=raw["job"],
        rounds=len(timed),
        **arms,
        speed={m: arms["cuda"][m] / arms["jax"][m] for m in ("full", "learner")},
    )


def control(data, kind, accepted=True):
    assert data["pre_step"] > 0 and len(data["pre"]) == 3
    assert data["kind"] == kind and data["batch"] == 4096
    trials = data["trials"]
    assert (
        len(trials) == 6
        and all(c["relative_grad"] < 1e-4 for c in data["grad"])
        and len(data["grad"]) == 2
    )
    for row in trials:
        for name in ("base", "layout", "stream", "jax"):
            r = row[name]
            assert (
                0 < r["seconds"] < math.inf and r["drift"] < 1e-4 and r["loss0"] < 1e-4
            )
            assert r["steps"] == 2 * math.ceil(data["valid"] / 8192)
            if name != "jax" and accepted:
                assert r["post"] == row["base"]["post"] and r["rmse"] == 0
    t = trials[1:]
    return dict(
        initial_steps=data["pre_step"],
        decisions=data["valid"],
        seconds={
            k: median(r[k]["seconds"] for r in t)
            for k in ("base", "layout", "stream", "jax")
        },
        stages={
            k: {
                s: median(r[k]["stages"][s] for r in t)
                for s in ("compact", "gae", "verify", "train")
            }
            for k in ("base", "stream")
        },
        ratios={
            k: median(r[k]["seconds"] / r["stream"]["seconds"] for r in t)
            for k in ("base", "jax")
        },
        max_rmse=max(r["stream"]["rmse"] for r in t),
    )


def teacher_content(path):
    # The raw file hash still binds each run to its own metadata. Only these
    # two bookkeeping fields vary when regenerating identical demonstrations.
    meta = read(path)
    meta.pop("job", None)
    for fold in meta["shards"]:
        fold.pop("elapsed_s", None)
    return meta


def provenance(root, kind):
    original = read(SOURCE / kind / "train-8192.json")
    inputs = root / "inputs"
    if not inputs.exists() or root.resolve() == DATA.resolve():
        return original
    teacher = inputs / "teacher.json"
    if teacher_content(teacher) != teacher_content(SOURCE / "teacher.json"):
        raise ValueError("regenerated teacher data differs from the reference")
    source = hashlib.sha256(teacher.read_bytes()).hexdigest()
    bc = read(inputs / kind / "bc.json")
    pilot = min(bc["pilot"], key=lambda row: abs(row["wins"] - 0.84))
    assert bc["source"] == source and bc["teacher"] == "open_ukeire"
    assert bc["kind"] == kind and bc["params"] == original["params"]
    assert bc["selected"] == pilot["scale"] == 1
    assert re.fullmatch("[a-f0-9]{64}", bc["post"]) and bc["post"] == pilot["initial"]
    return dict(
        source=source, bc=bc["post"], initial=pilot["initial"], params=bc["params"]
    )


def audit(root=DATA):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the continuous audit")
    root = Path(root)
    summary = dict(runs=[], controls={}, low_controls={}, resume={})
    flat = []
    for k in KINDS:
        before = provenance(root, k)

        def record(path):
            raw = read(root / path)
            for tag in ("source", "bc", "initial", "params"):
                if raw[tag] != before[tag]:
                    raise ValueError(f"{path}: mismatched {tag}")
            return raw

        summary["controls"][k] = control(record(f"controls/{k}.json"), k)
        low = record(f"controls/low/{k}.json")
        assert low["lr"] == 3e-5
        summary["low_controls"][k] = control(low, k)
        for n in BATCHES:
            seen = {}
            phases = dict(RATES)
            if n == 512:
                phases["anchor"] = 3e-5
            for label, lr in phases.items():
                raw = record(f"{label}/{k}-{n}-93011.json")
                beta = 0.2 if label == "anchor" else 0.0
                assert raw.get("anchor_coef", 0.0) == beta
                seen[label] = raw
                summary["runs"].append(
                    dict(condition=label, anchor_coef=beta, **summarize(raw, k, n, lr))
                )
                for row in raw["history"]:
                    for side in BACKENDS:
                        entry = row[side]
                        flat.append(
                            dict(
                                kind=k,
                                condition=label,
                                anchor_coef=beta,
                                tables=n,
                                lr=lr,
                                backend=side,
                                iteration=row["index"],
                                warmup=row["index"] == 0,
                                seed=row["seed"],
                                shared_s=row["shared_s"],
                                **{
                                    key: val
                                    for key, val in entry.items()
                                    if key not in ("before", "after")
                                },
                                **{
                                    "before_" + key: val
                                    for key, val in entry["before"].items()
                                },
                                **{
                                    "after_" + key: val
                                    for key, val in entry["after"].items()
                                },
                            )
                        )
            for variant in seen.values():
                assert variant["initial_state"] == seen["base"]["initial_state"]
                for side in BACKENDS:
                    a, b = seen["base"]["history"][0][side], variant["history"][0][side]
                    assert all(
                        a[m] == b[m]
                        for m in (
                            "pay",
                            "hands",
                            "wins",
                            "open_seats",
                            "decisions",
                            "permutation",
                        )
                    )
            if n == 512:
                resumed = record(f"restart/{k}-512-93022.json")
                agreement = []
                for new in resumed["history"]:
                    old = seen["base"]["history"][new["index"] + 11]
                    assert new["seed"] == old["seed"]
                    for side in BACKENDS:
                        assert (
                            new[side]["before"] == old[side]["before"]
                            and new[side]["pay"] == old[side]["pay"]
                        )
                        assert state_id(new[side]["after"]) == state_id(
                            old[side]["after"]
                        )
                        agreement.append(True)
                assert len(agreement) == 6
                summary["resume"][k] = len(agreement)
    rejected = root / "controls" / "transformer-all-shapes.json"
    if rejected.exists():
        summary["tail_control"] = control(read(rejected), "transformer", False)
    check = read(root / "controls" / "checked-cuda.json")
    assert check["adam_steps"] == 5 and check["max_parameter_error"] < 1e-6
    assert [v[0] for v in check["gae"]] == [1, 3, 31, 32, 33, 257]
    assert [v["n"] for v in check["anchor"]] == [1, 17, 8192]
    assert all(max(v["grad"], v["loss"]) < 1e-5 for v in check["anchor"])
    padding = read(root / "controls" / "padding.json")
    assert [(r["count"], r["adam"]) for r in padding] == [
        (8209, 4),
        (8187, 6),
        (8192, 8),
    ]
    assert all(max(r["max_weights"], r["max_loss"]) < 1e-5 for r in padding)
    return summary, flat


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=DATA)
    p.add_argument("--out", type=Path)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    summary, flat = audit(a.root)
    for r in summary["runs"]:
        print(
            r["kind"],
            r["n"],
            r["condition"],
            *(round(r["speed"][k], 4) for k in ("learner", "full")),
            *(round(r[b]["last_win"], 4) for b in BACKENDS),
        )
    if a.out:
        a.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if a.csv:
        with a.csv.open("w", newline="") as f:
            wr = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in flat for k in row))
            )
            wr.writeheader()
            wr.writerows(flat)
