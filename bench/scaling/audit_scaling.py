"""Recompute and audit the RTX 4090 single- and multi-GPU scaling records."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/scaling-4090-2026-12-27"
MODELS = ("transformer", "resnet", "mlp")
CASES = (
    (1, 512),
    (1, 4096),
    (1, 8192),
    (2, 2048),
    (4, 1024),
    (2, 4096),
    (4, 4096),
)


def audit(directory=DEFAULT, *, rerun=False):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the scaling audit")
    directory = Path(directory)
    summary = {}
    steady_decisions = 0
    multi_updates = 0
    total_all_reduces = 0
    max_drift = 0.0

    for model in MODELS:
        summary[model] = {}
        initial = None
        for world, tables in CASES:
            path = directory / f"{model}-w{world}-n{tables}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg = data["config"]
            assert cfg["model"] == model
            assert cfg["world"] == world and cfg["tables"] == tables
            assert (
                cfg["tf32"] is False and cfg["epochs"] == 2 and cfg["minibatch"] == 8192
            )
            assert len(cfg["devices"]) == world
            if not rerun:
                assert all(
                    d["sm"] == [8, 9] and "4090" in d["name"] for d in cfg["devices"]
                )
            assert cfg.get("initialization", "open_ukeire") == "open_ukeire"
            assert cfg["anchor_coef"] == (0.0 if model == "mlp" else 0.2)
            assert cfg["lr"] == 3e-5 and cfg["deal"] == "native_red_4p"
            init = data["initial"]
            assert len(init) == world
            assert len({s["p"] for s in init}) == 1
            assert len({s["m"] for s in init}) == 1
            assert len({s["v"] for s in init}) == 1
            assert all(s["step"] == 0 for s in init)
            if initial is None:
                initial = init[0]["p"]
            assert init[0]["p"] == initial

            history = data["history"]
            assert cfg["warmup"] == 1 and cfg["rounds"] == 5 and len(history) == 6
            steady_rates = []
            steady_totals = []
            steady_reduce_fracs = []
            prev_step = 0
            for idx, entry in enumerate(history):
                assert entry["warmup"] is (idx == 0)
                ranks = entry["ranks"]
                assert len(ranks) == world
                steps = 2 * math.ceil(max(r["decisions"] for r in ranks) / 8192)
                states = [r["after"] for r in ranks]
                for key in ("p", "m", "v", "step"):
                    assert len({s[key] for s in states}) == 1
                step = states[0]["step"]
                assert step == prev_step + steps
                prev_step = step
                if world > 1:
                    multi_updates += 1
                    total_all_reduces += ranks[0]["all_reduces"]
                    assert len({r["all_reduces"] for r in ranks}) == 1
                for rank, r in enumerate(ranks):
                    assert r["rank"] == rank and r["decisions"] > 0
                    assert r["seed"] == cfg["seed"] + rank * cfg["rank_stride"] + idx
                    assert r["steps"] == steps and r["all_reduces"] == (
                        steps if world > 1 else 0
                    )
                    assert 0 < r["total_s"] < math.inf
                    assert math.isclose(r["total_s"], r["collect_s"] + r["learn_s"])
                    assert r["finite"] is True
                    assert r["errors"] == 0 and r["unsettled"] == 0
                    assert r["bad_matches"] == 0 and r["bad_pay"] == 0
                    assert r["drift"] < 1e-4
                    max_drift = max(max_drift, r["drift"])
                if not entry["warmup"]:
                    dec = sum(r["decisions"] for r in ranks)
                    total_s = max(r["total_s"] for r in ranks)
                    red_s = sum(r["all_reduce_s"] for r in ranks) / world
                    steady_decisions += dec
                    steady_rates.append(dec / total_s)
                    steady_totals.append(total_s)
                    steady_reduce_fracs.append(red_s / total_s)
            summary[model][f"w{world}-n{tables}"] = {
                "rate_median": median(steady_rates),
                "rate_min": min(steady_rates),
                "rate_max": max(steady_rates),
                "total_s_median": median(steady_totals),
                "reduce_frac_median": median(steady_reduce_fracs),
            }

        base_t = summary[model]["w1-n4096"]["total_s_median"]
        base_r = summary[model]["w1-n4096"]["rate_median"]
        for w, n in ((2, 2048), (4, 1024)):
            rec = summary[model][f"w{w}-n{n}"]
            rec["strong_speedup"] = base_t / rec["total_s_median"]
            rec["strong_efficiency"] = rec["strong_speedup"] / w
        for w in (2, 4):
            rec = summary[model][f"w{w}-n4096"]
            rec["weak_efficiency"] = rec["rate_median"] / (w * base_r)

    assert multi_updates == 72
    if not rerun:
        assert steady_decisions == 449_581_149
        assert total_all_reduces == 32_782
    assert max_drift < 1e-4
    return {
        "cases": len(MODELS) * len(CASES),
        "steady_decisions": steady_decisions,
        "multi_updates": multi_updates,
        "all_reduces": total_all_reduces,
        "max_drift": max_drift,
        "models": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="validate a fresh 21-case sweep with its own hardware and decision counts",
    )
    args = parser.parse_args()
    if args.rerun and (
        args.directory is None or args.directory.resolve() == DEFAULT.resolve()
    ):
        parser.error("--rerun needs a separate results directory")
    out = audit(args.directory or DEFAULT, rerun=args.rerun)
    for model in MODELS:
        m = out["models"][model]
        print(
            f"{model:11s} "
            f"1x4096={m['w1-n4096']['rate_median']:10,.0f}/s  "
            f"strong4={m['w4-n1024']['strong_speedup']:.2f}x  "
            f"weak4={m['w4-n4096']['rate_median']:10,.0f}/s "
            f"({m['w4-n4096']['weak_efficiency'] * 100:.1f}%)"
        )
    print(
        f"Verified {out['cases']} cases, {out['steady_decisions']:,} steady decisions, "
        f"{out['multi_updates']} multi-GPU updates, {out['all_reduces']:,} all-reduces."
    )


if __name__ == "__main__":
    main()
