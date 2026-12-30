"""Recompute and audit the RTX 4090 paired RiichiForge vs MahJax+JAX records."""

import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "bench/results/cross-arch-4090-2026-12-27"
MODELS = ("mlp", "resnet", "transformer")
INFER_BATCHES = (512, 4096, 8192)
TRAIN_BATCHES = (512, 4096)


def _pair_dir(directory, model, batch):
    if model == "resnet" and batch == 4096:
        return directory / "70854" / model
    return directory / "70853" / model


def _summarize_ratios(ratios):
    return {
        "median": median(ratios),
        "low": min(ratios),
        "high": max(ratios),
    }


def audit(directory=DEFAULT):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the cross-architecture audit")
    directory = Path(directory)
    holdout = json.loads((directory / "holdout.json").read_text(encoding="utf-8"))[
        "inputs"
    ]
    assert set(holdout) == {"512", "4096", "8192"}

    infer_out = {}
    train_out = {}
    max_logits_err = 0.0
    max_value_err = 0.0
    matched_games = 0
    total_games = 0

    for model in MODELS:
        infer_out[model] = {}
        train_out[model] = {}
        for batch in INFER_BATCHES:
            path = _pair_dir(directory, model, batch) / f"infer-{batch}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["kind"] == model and data["batch"] == batch
            assert data["precision"]["sm"] == [8, 9]
            assert data["precision"]["matmul_tf32"] is False
            assert data["precision"]["cudnn_tf32"] is False
            assert data["precision"]["autocast"] is False
            assert data["input_sha256"] == holdout[str(batch)]
            assert len(data["trials"]) == 6
            assert data["logits_max"] < 1e-4 and data["value_max"] < 1e-4
            max_logits_err = max(max_logits_err, data["logits_max"])
            max_value_err = max(max_value_err, data["value_max"])
            rows = data["calls"] * batch
            steady = data["trials"][1:]
            cuda_rates = [rows / t["cuda"] for t in steady]
            jax_rates = [rows / t["jax"] for t in steady]
            ratios = [t["jax"] / t["cuda"] for t in steady]
            infer_out[model][str(batch)] = {
                "cuda": median(cuda_rates),
                "jax": median(jax_rates),
                "ratio": _summarize_ratios(ratios),
            }

        for batch in TRAIN_BATCHES:
            path = _pair_dir(directory, model, batch) / f"train-{batch}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["kind"] == model and data["batch"] == batch
            assert data["precision"]["sm"] == [8, 9]
            assert data["mahjax"] == "0.3.4" and data["optax"] == "0.2.6"
            assert len(data["trials"]) == 6
            assert data["matching_games"] == data["matching_pay"]
            assert data["matching_games"] >= batch - 1
            matched_games += data["matching_games"]
            total_games += batch

            steady = data["trials"][1:]
            cuda_steps = data["cuda"]["steps"]
            jax_steps = data["jax"]["steps"]
            collect_ratios = []
            learn_ratios = []
            e2e_ratios = []
            e2e_cuda = []
            e2e_jax = []
            for t in steady:
                assert t["cuda"]["steps"] == cuda_steps
                assert t["jax"]["steps"] == jax_steps
                assert t["cuda"]["repeat_max"] == 0.0
                assert t["jax"]["repeat_max"] == 0.0
                assert t["shared"]["first_loss_error"] < 1e-7
                c_col = cuda_steps / t["cuda"]["collect_s"]
                j_col = jax_steps / t["jax"]["collect_s"]
                collect_ratios.append(c_col / j_col)
                c_lrn = cuda_steps / t["cuda"]["learn_s"]
                j_lrn = cuda_steps / t["shared"]["jax_s"]
                learn_ratios.append(c_lrn / j_lrn)
                c_all = cuda_steps / (t["cuda"]["collect_s"] + t["cuda"]["learn_s"])
                j_all = jax_steps / (t["jax"]["collect_s"] + t["jax"]["learn_s"])
                e2e_cuda.append(c_all)
                e2e_jax.append(j_all)
                ratio = c_all / j_all
                assert ratio > 1.0
                e2e_ratios.append(ratio)

            train_out[model][str(batch)] = {
                "cuda_e2e": median(e2e_cuda),
                "jax_e2e": median(e2e_jax),
                "collect": _summarize_ratios(collect_ratios),
                "learn": _summarize_ratios(learn_ratios),
                "e2e": _summarize_ratios(e2e_ratios),
                "matching_games": data["matching_games"],
            }

    assert total_games == 13_824 and matched_games == 13_823
    return {
        "infer": infer_out,
        "train": train_out,
        "max_logits_err": max_logits_err,
        "max_value_err": max_value_err,
        "matched_games": matched_games,
        "total_games": total_games,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = audit(args.directory)
    for model in MODELS:
        for batch in TRAIN_BATCHES:
            rec = out["train"][model][str(batch)]
            inf = out["infer"][model][str(batch)]["ratio"]["median"]
            print(
                f"{model:11s} {batch:4d}  "
                f"infer={inf:.3f}x  "
                f"learn={rec['learn']['median']:.3f}x  "
                f"collect={rec['collect']['median']:.3f}x  "
                f"e2e={rec['e2e']['median']:.3f}x "
                f"[{rec['e2e']['low']:.3f}, {rec['e2e']['high']:.3f}]"
            )
    print(
        f"Verified 9 inference cases and 6 paired runs "
        f"({out['matched_games']:,}/{out['total_games']:,} matching tables, "
        f"max logits err {out['max_logits_err']:.3e})."
    )


if __name__ == "__main__":
    main()
