"""Audit public aggregates without accessing any game logs or a GPU."""

import argparse
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "results/tenhou-2026-12-13"


def read(path):
    return json.loads(path.read_text())


def audit(root):
    data = read(root / "summary.json")
    coverage = read(root / "coverage.json")
    runs = [read(root / f"{key}.json") for key in ("cpu", "cuda", "mahjax")]
    n = data["selected"]
    assert n == data["parsed"] == data["unique_initial_deals"] == 100000
    assert data["errors"] == {} and n <= data["eligible_ids"] <= data["rows"]
    assert data["hands"] == sum(coverage[k] for k in ("tsumo", "ron", "draw"))
    assert 0 <= coverage["double_ron"] <= coverage["ron"]
    assert len({r["prompt_sha256"] for r in runs}) == 1
    assert len({r["report_sha256"] for r in runs}) == 1
    for r, key in zip(runs, ("cpu", "cuda", "mahjax")):
        assert r["backend"] == key and r["cohort_sha256"] == data["cohort_sha256"]
        assert r["n"] == r["passed"] == n and r["outcomes"] == {"pass": n}
        assert r["hands"] == r["passed_game_hands"] == data["hands"]
        assert r["normalization"] == runs[0]["normalization"]
        # One tape record per ron hand, extra prompts for additional winners.
        assert r["prompts"] == (
            data["records"]
            + coverage["double_ron"]
            + r["passes"]
            + r["confirmations"]
            + 3 * r["normalization"]["inferred_triple_ron"]
        )
        for name in ("passes", "confirmations", "prompts"):
            assert r[name] == runs[0][name]
    reverse = read(root / "reverse-cpu.json")
    assert reverse["cohort_sha256"] == data["cohort_sha256"]
    assert reverse["report_sha256"] == runs[0]["report_sha256"]
    assert reverse["passed"] == n
    stages = read(root / "stages.json")
    for stage in ("initial", "normalized", "ippatsu_fixed"):
        a, b = (stages[stage][key] for key in ("cpu", "cuda"))
        assert a["cohort_sha256"] == b["cohort_sha256"] == data["cohort_sha256"]
        assert a["report_sha256"] == b["report_sha256"]
        assert a["outcomes"] == b["outcomes"] and sum(a["outcomes"].values()) == n
    assert stages["standalone_mahjax"]["report_sha256"] == runs[0]["report_sha256"]
    direct = stages["final_cpu_without_normalization"]
    assert direct["cohort_sha256"] == data["cohort_sha256"]
    assert direct["passed"] + runs[0]["normalization"]["affected_games"] == n
    return n, data["hands"], runs[0]["prompts"]


def coverage_from_parts(parts):
    import numpy as np

    results = np.zeros(4, np.int64)
    doubles = replacements = west = 0
    for part in sorted(parts.glob("part-*.npz")):
        with np.load(part) as data:
            m = data["meta"]
        results += np.bincount(m[:, 12], minlength=4)
        doubles += int(
            np.count_nonzero((m[:, 12] == 2) & ((m[:, 13] & (m[:, 13] - 1)) != 0))
        )
        replacements += int(m[:, 17].sum())
        west += int(np.count_nonzero(m[:, 0] >= 8))
    return dict(
        tsumo=int(results[1]),
        ron=int(results[2]),
        draw=int(results[3]),
        double_ron=doubles,
        rinshan_draws=replacements,
        west_hands=west,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEFAULT)
    p.add_argument(
        "--parts",
        type=Path,
        help="also recalculate coverage from private prepared data",
    )
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    if args.parts:
        assert coverage_from_parts(args.parts) == read(args.results / "coverage.json")
    print(*audit(args.results))
