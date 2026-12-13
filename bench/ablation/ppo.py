"""One-at-a-time CUDA ablations on complete hanchans with restored Adam state."""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import triton

from controls import change, configure
from rules import sources
from mahjong.rl.device_ppo import ArenaPPO, config

ARMS = [
    "full",
    "repeat_full",
    "general_agari",
    "enumerate_waits",
    "split_relu",
    "split_backward",
    "split_score",
    "no_cache",
    "no_rollout_graph",
    "no_update_graph",
]
FIELDS = (
    "frames",
    "actions",
    "old_log_prob",
    "old_value",
    "targets",
    "advantages",
    "rewards",
    "stats",
)


def state_tensors(model):
    train = model.trainer
    for param in train.public_model.parameters():
        yield param.detach()
        for key, x in sorted(train.optimizer.state.get(param, {}).items()):
            assert isinstance(x, torch.Tensor), key
            yield x


def digest(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def restore(model, snapshot, seed):
    # Loading an optimizer state_dict would replace the storage captured by
    # the Adam graph. Restore in place, and only change the deals and shuffles.
    tensors = list(state_tensors(model))
    assert len(tensors) == len(snapshot)
    for dst, src in zip(tensors, snapshot):
        assert dst.shape == src.shape and dst.dtype == src.dtype
        dst.copy_(src)
    model.rng.manual_seed(seed)
    model.config = replace(model.config, seed=seed)
    t = model.trainer
    t.matches = model.arena.n
    t.updates = 1
    t.decisions = 0


def measure(model, arm, seed):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize()
    # Reset high-water mark after graph warm-up. Measure incremental allocations
    # only, since other arms coexist and retain their private graph pools.
    start_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with change(arm):
        t0 = time.perf_counter()
        events[0].record()
        data = model.collect()
        events[1].record()
        events[1].synchronize()
        mid = time.perf_counter()
        report = model.update()
        events[2].record()
        events[2].synchronize()
        end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated() - start_bytes
    assert not report["early_stop_kl"] and report[
        "optimizer_steps"
    ] == model.config.epochs * math.ceil(report["decisions"] / model.config.minibatch_size)
    assert report["behavior_log_prob_max_error"] <= 1e-4
    row = dict(
        arm=arm,
        seed=seed,
        collect_s=mid - t0,
        update_s=end - mid,
        total_s=end - t0,
        collect_ms=events[0].elapsed_time(events[1]),
        update_ms=events[1].elapsed_time(events[2]),
        temp_mib=peak / 2**20,
        decisions=report["decisions"],
        hands=report["hands"],
        ticks=report["ticks"],
        steps=report["optimizer_steps"],
        loss=report["loss"],
        drift=report["behavior_log_prob_max_error"],
        width=model.learner.width,
    )
    return row, data


def run(args):
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    cfg = config(args.n, args.minibatch, blocks=16, seed=92013)
    arms = args.arms or (ARMS + (["no_persistent"] if args.n <= 512 else []))
    assert arms[0] == "full" and len(arms) == len(set(arms))
    output = dict(
        n=args.n,
        minibatch=args.minibatch,
        blocks=16,
        rules="mahjax_red_4p",
        arms=arms,
        version=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
        sm=list(torch.cuda.get_device_capability()),
        seed=cfg.seed,
        rounds=args.rounds,
        warmup=[],
        runs=[],
    )
    with ExitStack() as stack:
        models = {}
        for arm in arms:
            # The two rule controls share the same isolated compilation path
            # as the full reference. repeat_full uses the stock unmodified module.
            control = arm if arm in ("general_agari", "enumerate_waits") else "full"
            with nullcontext() if arm == "repeat_full" else sources(control):
                m = stack.enter_context(ArenaPPO(cfg, limit=2048, chunk=64, rules=output["rules"]))
            configure(m, arm)
            models[arm] = m
            row, batch = measure(m, arm, cfg.seed)
            row["state"] = digest(state_tensors(m))
            output["warmup"].append(row)
            print(
                "warmup",
                arm,
                round(row["total_s"], 3),
                row["decisions"],
                row["state"][:10],
                "GPU GiB",
                round(torch.cuda.memory_allocated() / 2**30, 2),
                flush=True,
            )
            if arm == "full":
                snapshot = [x.clone() for x in state_tensors(m)]
                output["initial"] = row["state"]
            del batch
        for trial in range(args.rounds):
            seed = args.seed + trial
            # Distribute starting positions across the available paired blocks.
            shift = (
                trial % len(arms) if len(arms) <= args.rounds else trial * len(arms) // args.rounds
            )
            order = arms[shift:] + arms[:shift]
            reference = None
            initial_state = {}
            for arm in order:
                model = models[arm]
                restore(model, snapshot, seed)
                assert digest(state_tensors(model)) == output["initial"]
                row, data = measure(model, arm, seed)
                row["post"] = digest(state_tensors(model))
                row["weights"] = digest(model.trainer.public_model.parameters())
                initial_state[arm] = torch.cat(
                    [p.detach().flatten() for p in model.trainer.public_model.parameters()]
                )
                row["trace"] = digest(
                    data[k] for k in ("actions", "old_log_prob", "old_value", "stats")
                )
                if reference is None:
                    reference = {k: data[k] for k in FIELDS}
                row["different_fields"] = [
                    k for k in FIELDS if not torch.equal(data[k], reference[k])
                ]
                output["runs"].append(row)
                print(
                    trial,
                    arm,
                    round(row["collect_s"], 4),
                    round(row["update_s"], 4),
                    row["decisions"],
                    row["post"][:10],
                    row["different_fields"],
                    flush=True,
                )
                del data
            for x in output["runs"][-len(order) :]:
                d = initial_state[x["arm"]] - initial_state["full"]
                x["weight_max_diff"] = float(d.abs().amax())
                x["weight_rel_l2"] = float(d.norm() / initial_state["full"].norm())
            args.out.write_text(json.dumps(output, indent=2, allow_nan=False))
            del reference
    output["complete"] = True
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--minibatch", type=int, required=True)
    p.add_argument("--seed", type=int, default=97100)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument(
        "--arms", nargs="+", choices=ARMS + ["no_persistent", "split_forward", "split_residual"]
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or args.rounds < 1:
        p.error("assertions and positive trial count required")
    run(args)
