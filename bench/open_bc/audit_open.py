"""Recompute the open-hand study using only aggregate records and Python."""

import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "results/open-bc-2026-12-14"
sys.path.insert(0, str(HERE.parent / "heuristic"))
from audit import (  # noqa: E402
    KINDS,
    SIZES,
    METRICS,
    read,
    verify_folds,
    clone,
    measure,
    check_actions,
    check_generalization,
)


def calls(counts):
    assert len(counts) == 87 and all(type(v) is int and v >= 0 for v in counts)
    return dict(chi=sum(counts[78:84]), pon=sum(counts[75:77]), kan=counts[77])


def data_info(root):
    teacher = read(root / "teacher.json")
    assert (
        teacher["teacher"] == "open_ukeire" and teacher["rules"] == "red_4p/half/auto"
    )
    expected = hashlib.sha256((HERE / "teacher.cpp").read_bytes()).hexdigest()
    data = verify_folds(root / "teacher.json", teacher, expected, 620010)
    v = read(root / "inputs.json")
    assert v["source"] == data["source"] and v["regenerated"] is True
    for f, check in zip(teacher["shards"], v["folds"], strict=True):
        counts = f["actions"]
        assert sum(counts) == f["prompts"] and not sum(counts[37:71])
        order = check["call_order"]
        assert (
            len(order) == 4
            and 4 * f["hands"] >= order[0]
            and sorted(order, reverse=True) == order
        )
        assert (
            sum(order)
            == sum(calls(counts).values())
            <= check["opportunities"]
            <= f["choices"]
        )
        assert check["opportunities"] - sum(order) <= counts[84]
    totals = list(
        map(sum, zip(*(f["actions"] for f in teacher["shards"]), strict=True))
    )
    exposed = sum(f["call_order"][0] for f in v["folds"])
    data["teacher_calls"] = dict(
        **calls(totals),
        seat_rate=exposed / (4 * data["all"]["hands"]),
        open_seats=exposed,
        opportunities=sum(f["opportunities"] for f in v["folds"]),
    )
    data["inputs"] = {int(n): h for n, h in v["inputs"].items()}
    assert set(data["inputs"]) == set(SIZES)
    hold = read(root / "holdout.json")
    last = teacher["shards"][5]
    assert hold["obs"] == last["obs_sha"] and hold["labels_sha"] == last["labels_sha"]
    assert hold["total"] == v["folds"][5]["opportunities"]
    assert hold["teacher_calls"] == sum(last["actions"][75:84])
    q = hold["teacher_calls"] / hold["total"]
    data["students"] = {}
    for k in KINDS:
        stats = read(root / k / "bc.json")
        assert stats["teacher"] == "open_ukeire"
        bc = clone(root / k, data)
        assert bc["epochs"] == {"mlp": 16, "resnet": 10, "transformer": 6}[k]
        fit = hold["models"][k]
        assert fit["initial"] == bc["initial"]
        assert all(
            0 <= fit[key] <= 1
            for key in (
                "mean_call",
                "given_call",
                "given_pass",
                "match_action",
                "brier",
            )
        )
        assert isclose(fit["constant_brier"], q * (1 - q))
        assert isclose(
            fit["mean_call"], fit["given_call"] * q + fit["given_pass"] * (1 - q)
        )
        data["students"][k] = bc
    data["holdout"] = hold
    return data


def verify_composition(folder, z):
    n = z["tables"]
    evidence = read(folder / f"actions-{n}.json")
    extra = check_actions(folder, z)
    hist = evidence["seat_hist"]
    by_hand = evidence["hand_hist"]
    hands = z["cuda_hands"]
    assert len(hist) == len(by_hand) == 5
    assert all(type(q) is int and q >= 0 for q in hist + by_hand)
    assert sum(hist) == 4 * hands and sum(by_hand) == hands
    opened = sum(hist[1:])
    assert opened == sum(i * v for i, v in enumerate(by_hand))
    assert extra["open_calls"] == sum(i * v for i, v in enumerate(hist))
    assert extra["open_calls"] + evidence["declined"] == extra["calls_offered"]
    assert 0 < extra["calls_offered"] <= z["cuda_decisions"]
    freq = calls(evidence["action_counts"])
    assert sum(freq.values()) == extra["open_calls"]
    return dict(
        **extra,
        **freq,
        open_seats=opened,
        seat_rate=opened / (4 * hands),
        any_exposed=sum(by_hand[1:]) / hands,
        multiple_calls=sum(hist[2:]) / (4 * hands),
        calls_per_hand=extra["open_calls"] / hands,
        uptake=extra["open_calls"] / extra["calls_offered"],
    )


def compute(root, kind, n, data, *, composition=True):
    path = root / kind
    z = measure(path, n, data["students"][kind], data, data["inputs"])
    train = read(path / f"train-{n}.json")
    for arm in ("cuda", "jax"):
        assert 0 < train[arm]["wins"] <= train[arm]["hands"]
        z[arm + "_wins"] = train[arm]["wins"]
        trials = [r[arm] for r in train["trials"][1:]]
        z[arm + "_seconds"] = median(r["collect_s"] + r["learn_s"] for r in trials)
        z[arm + "_learning_share"] = median(
            r["learn_s"] / (r["collect_s"] + r["learn_s"]) for r in trials
        )
    if composition:
        z.update(verify_composition(path, z))
    return z


def audit_open(root=DEFAULT):
    data = data_info(root)
    p = root / "confirm.json"
    data["fresh"] = check_generalization(p, data["students"])
    trials = read(p)["trials"]
    for k in KINDS:
        rows = [r for r in trials if r["kind"] == k]
        counts = {a: sum(r["calls"][a] for r in rows) for a in ("chi", "pon", "kan")}
        assert min(counts.values()) > 0
        data["fresh"][k].update(
            counts, calls_per_hand=sum(counts.values()) / data["fresh"][k]["hands"]
        )
    data["results"] = [compute(root, k, n, data) for k in KINDS for n in SIZES]
    return data


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=DEFAULT)
    p.add_argument("--out", type=Path)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    d = audit_open(a.root)
    rows = []
    for r in d["results"]:
        flat = {k: v for k, v in r.items() if k not in METRICS}
        for m in METRICS:
            flat.update({m + "_" + k: v for k, v in r[m].items()})
        rows.append(flat)
        print(
            r["model"],
            r["tables"],
            f"wins={r['cuda_win']:.2%}",
            f"open={r['seat_rate']:.2%}",
            *(f"{m}={r[m]['ratio']:.3f}" for m in METRICS),
        )
    if a.out:
        a.out.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    if a.csv:
        with a.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
