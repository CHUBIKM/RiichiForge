"""Online, hand-level natural policy gradient for four-player hanchan.

Run via python -m mahjong.rl.linear {train,eval}. Native sampling records the
sum of eligible action scores per seat per hand. There is no imitation target,
shanten bonus or opponent information in the reward.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import mahjong_linear as native

FEATURES = list(native.features)
VERSION = 1
COMPACT = 52  # original actor, append-only public feature contract
CONTEXTUAL = 117
LOOKAHEAD = 160
DEFENSE = 238
BASELINE = "fixed_shanten_ukeire_v1"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_policy(path):
    data = json.loads(Path(path).read_text())
    names = data["features"]
    if data["version"] != VERSION or names not in (
        FEATURES[:COMPACT],
        FEATURES[:CONTEXTUAL],
        FEATURES[:LOOKAHEAD],
        FEATURES[:DEFENSE],
        FEATURES,
    ):
        raise ValueError("incompatible public feature contract")
    weights = np.array(data["weights"], dtype=np.float64)
    if weights.shape != (len(names),) or not np.all(np.isfinite(weights)) or np.abs(weights).max() > 1000:
        raise ValueError("invalid linear policy")
    return np.pad(weights, (0, len(FEATURES) - len(names)))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def natural_step(traces, decisions, damping, radius, cap):
    """Damped empirical Fisher; radius bounds the local quadratic step.

    Each score is a sum of conditionally zero-mean gradients, so cross-time
    terms in its outer product vanish in expectation. No action resampling.
    """
    if (
        decisions <= 0
        or not all(np.isfinite(x) and x > 0 for x in (damping, radius, cap))
        or not np.isfinite(traces).all()
    ):
        raise ValueError("invalid training inputs")
    scores, advantage = traces[:, :-1], traces[:, -1]
    fisher = scores.T @ scores / decisions
    gradient = scores.T @ advantage / decisions
    step = np.linalg.solve(fisher + damping * np.eye(len(gradient)), gradient)
    scale = max(1e-15, np.sqrt(max(0, step @ fisher @ step)) / radius, np.abs(step).max() / cap)
    update = step / scale
    if not np.isfinite(update).all():
        raise ArithmeticError("non-finite natural gradient")
    return update, float(update @ fisher @ update / 2)


def train(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        k: v
        for k, v in vars(args).items()
        if k not in ("output", "resume", "command", "threads", "learner", "check_cuda")
    }
    widths = {"compact": COMPACT, "contextual": CONTEXTUAL, "lookahead": LOOKAHEAD, "defense": DEFENSE}
    width = next((n for flag, n in widths.items() if getattr(args, flag, False)), len(FEATURES))
    begin = DEFENSE if getattr(args, "deep_only", False) else 0
    if begin and (not cfg.get("initial") or width <= begin):
        raise ValueError("deep-only needs an initial policy and the full feature contract")
    cfg["width"] = width
    initial = cfg.pop("initial", None)
    paths = cfg.pop("snapshot", [])
    snapshots = [load_policy(p) for p in paths]
    if snapshots:
        cfg["snapshots_sha256"] = [file_hash(p) for p in paths]
    weights = np.zeros(len(FEATURES))
    if initial is not None:
        weights = load_policy(initial)
        if np.any(weights[width:]):
            raise ValueError("initial model wider than requested feature set")
        cfg["initial_sha256"] = file_hash(initial)
    count = hands = frozen = 0
    start = 0
    seconds = 0.0
    if args.resume:
        ckpt = json.loads((root / "latest.json").read_text())
        # The first checkpoints predate the explicit feature-width CLI.
        previous = dict(ckpt["config"], width=len(ckpt["features"]))
        for flag in (*widths, "deep_only"):
            previous.pop(flag, None)
        current = {k: v for k, v in cfg.items() if k not in (*widths, "deep_only")}
        if previous != current or ckpt["config"].get("deep_only", False) != bool(begin):
            raise ValueError("resume requires the original training configuration")
        weights = load_policy(root / "latest.json")
        # Restore the public export if a crash occurred between the two atomic writes.
        write_json(
            root / "actor.json", {key: ckpt[key] for key in ("version", "features", "weights", "update")}
        )
        frozen = ckpt.get("frozen_decisions", 0)
        start, count, hands, seconds = (ckpt[k] for k in ("update", "decisions", "hands", "seconds"))
    elif (root / "latest.json").exists():
        raise FileExistsError("use --resume or a fresh directory")
    cuda = None
    if getattr(args, "learner", "cpu") == "cuda":
        from .cuda_learner import CudaLearner

        cuda = CudaLearner()
    elif getattr(args, "check_cuda", False):
        raise ValueError("--check-cuda requires --learner cuda")
    for iteration in range(start, args.updates):
        clock = time.perf_counter()
        # Counter-based batches allow exact restarts without consuming the eval RNG.
        rng = np.random.default_rng([args.seed, iteration])
        seeds = rng.bit_generator.random_raw(args.matches)
        batch = native.batch(
            seeds,
            weights,
            args.threads,
            True,
            args.gae_lambda,
            snapshots=snapshots,
            search=width > CONTEXTUAL,
            deep=width > DEFENSE,
        )
        frozen += batch["frozen_decisions"]
        collected = time.perf_counter()
        frac = iteration / max(1, args.updates - 1)
        anneal = max(0.1, min(1.0, 2 * (1 - frac)))
        traces = batch["traces"]
        if begin or width < len(FEATURES):
            traces = np.column_stack((traces[:, begin:width], traces[:, -1]))
        step_args = (traces, batch["decisions"], args.damping, args.radius * anneal, args.cap * anneal)
        delta, kl = (cuda.step if cuda is not None else natural_step)(*step_args)
        if cuda is not None and args.check_cuda:
            reference, reference_kl = natural_step(*step_args)
            cuda.metrics["max_abs_delta_error"] = float(np.abs(delta - reference).max())
            cuda.metrics["abs_kl_error"] = abs(kl - reference_kl)
            if not np.allclose(delta, reference, atol=1e-9, rtol=1e-8) or abs(kl - reference_kl) > 1e-10:
                raise ArithmeticError("CUDA/CPU update mismatch")
        weights[begin:width] += delta
        elapsed = time.perf_counter() - clock
        seconds += elapsed
        count += batch["decisions"]
        hands += len(batch["traces"]) // 4
        version = iteration + 1
        actor = dict(
            version=VERSION, features=FEATURES[:width], weights=weights[:width].tolist(), update=version
        )
        record = dict(
            **actor,
            config=cfg,
            decisions=count,
            frozen_decisions=frozen,
            hands=hands,
            seconds=seconds,
            collect_seconds=collected - clock,
            update_seconds=elapsed - (collected - clock),
            entropy=batch["entropy"],
            estimated_kl=kl,
            threads=args.threads,
            learner="cuda" if cuda is not None else "cpu",
            cuda=cuda.metrics if cuda is not None else None,
            settlement_sha256=hashlib.sha256(batch["records"].tobytes()).hexdigest(),
        )
        write_json(root / "updates" / f"{version:04d}.json", record)
        write_json(root / "latest.json", record)
        write_json(root / "actor.json", actor)
        if version % 10 == 0 or version in (1, args.updates):
            print(
                f"u{version} {count:,} decisions, {seconds:.2f}s, {count / seconds:.0f} d/s, "
                f"entropy={batch['entropy']:.3f}, local KL={kl:.5f}",
                flush=True,
            )


def clustered(values, *, samples=20000, seed=120217):
    """Resample wall means, retaining all seats (and paired policies) together."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("at least two complete four-seat blocks required")
    means = values.mean(axis=1)
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    for start in range(0, samples, 256):
        group = draws[start : start + 256]
        group[:] = rng.choice(means, (len(group), len(means))).mean(axis=1)
    return dict(mean=float(means.mean()), ci95=np.quantile(draws, [0.025, 0.975]).tolist())


def summarize(records):
    # Native rows are in [wall, rotated hero, absolute seat, statistic] order.
    all_seats = np.asarray(records)
    if (
        all_seats.ndim != 3
        or all_seats.shape[1:] != (4, 7)
        or len(all_seats) % 4
        or not (np.sort(all_seats[:, :, 0], axis=1) == np.arange(1, 5)).all()
        or not (all_seats[:, :, 1].sum(axis=1) == 100000).all()
        or not (all_seats[:, :, 6] > 0).all()
    ):
        raise ValueError("invalid or incomplete match records")
    hero = all_seats[np.arange(len(all_seats)), np.arange(len(all_seats)) % 4]
    ranks = hero[:, 0].reshape(-1, 4)
    hands = int(hero[:, 6].sum())
    result = dict(
        matches=len(hero),
        hands=hands,
        rank=clustered(ranks),
        placements=np.bincount(hero[:, 0], minlength=5)[1:].tolist(),
        mean_points=float(hero[:, 1].mean()),
    )
    for idx, name in enumerate(("win", "deal_in", "open", "riichi"), 2):
        result[name + "_rate"] = float(hero[:, idx].sum() / hands)
    return result, ranks


def evaluate(args):
    if args.walls < 2 or not 0 <= args.first <= 2**64 - args.walls:
        raise ValueError("invalid evaluation seed range")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    opponent = None if args.opponent is None else load_policy(args.opponent)
    seeds = list(range(args.first, args.first + args.walls))
    report = dict(
        first=args.first,
        walls=args.walls,
        opponent=BASELINE if opponent is None else file_hash(args.opponent),
        actor_sha256=file_hash(args.actor),
        rule="mahjong_soul_four_player",
        dealer=0,
        bootstrap_unit="four-seat wall",
        bootstrap_samples=20000,
        bootstrap_seed=120217,
    )
    data = {"seeds": np.array(seeds, dtype=np.uint64)}
    ranks = {}
    for label, path in [("actor", args.actor), ("reference", args.reference)]:
        if path is None:
            continue
        frozen = load_policy(path)
        start = time.perf_counter()
        records = [
            native.batch(seeds[i : i + 128], frozen, args.threads, opponent=opponent)["records"]
            for i in range(0, len(seeds), 128)
        ]
        data[label] = np.concatenate(records)
        report[label + "_seconds"] = time.perf_counter() - start
        report[label], ranks[label] = summarize(data[label])
    if args.reference:
        report["reference_sha256"] = file_hash(args.reference)
        report["actor_minus_reference"] = clustered(ranks["actor"] - ranks["reference"])
    np.savez_compressed(root / "records.npz", **data)
    report["records_sha256"] = file_hash(root / "records.npz")
    write_json(root / "evaluation.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    training = subs.add_parser("train")
    training.add_argument("--seed", type=int, default=20261212)
    training.add_argument("--matches", type=int, default=1024)
    training.add_argument("--updates", type=int, default=100)
    training.add_argument("--gae-lambda", type=float, default=0.08)
    training.add_argument("--damping", type=float, default=0.002)
    training.add_argument("--radius", type=float, default=0.095)
    training.add_argument("--cap", type=float, default=1.0)
    training.add_argument(
        "--snapshot",
        type=Path,
        action="append",
        default=[],
        help="frozen historical self-play actor (repeatable)",
    )
    training.add_argument("--initial", type=Path, help="continue from a public self-play actor")
    group = training.add_mutually_exclusive_group()
    group.add_argument("--compact", action="store_true", help="52-feature ablation")
    group.add_argument("--contextual", action="store_true", help="117-feature ablation without draw search")
    group.add_argument("--lookahead", action="store_true", help="160-feature ablation")
    group.add_argument("--defense", action="store_true", help="238 features, no deeper scoring")
    training.add_argument("--deep-only", action="store_true", help="keep the first 238 coefficients frozen")
    training.add_argument("--learner", choices=("cpu", "cuda"), default="cpu")
    training.add_argument("--check-cuda", action="store_true", help="compare every CUDA step to NumPy")
    training.add_argument("--resume", action="store_true")
    testing = subs.add_parser("eval")
    testing.add_argument("--actor", type=Path, required=True)
    testing.add_argument("--opponent", type=Path)
    testing.add_argument("--reference", type=Path)
    testing.add_argument("--first", type=int, required=True)
    testing.add_argument("--walls", type=int, default=1024)
    for p in (training, testing):
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "train":
        if args.matches < 1 or args.updates < 1 or args.seed < 0:
            parser.error("invalid batch size, update count or seed")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
