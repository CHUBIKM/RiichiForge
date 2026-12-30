"""Single-node torchrun benchmark. See bench/scaling/REPRODUCE.md."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import native
from policy import from_bc, network, weights
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.mlp_ppo import MB
from mahjong.rl.models.fast_inference import PackedPolicy
from parallel import ParallelPPO
from state import capture_cuda, digest, summarize


def gather(item):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, item)
    return result


def initial_model(kind, root):
    """Load the selected policy on CPU, including archived pre-scaled exports."""
    model = network() if kind == "mlp" else TilePolicy(kind)
    expected = None
    if root is not None:
        folder = root / kind
        config = folder / "bc.json"
        info = json.loads(config.read_text()) if config.exists() else None
        if info and (info["kind"] != kind or info["teacher"] != "open_ukeire"):
            raise ValueError(f"invalid synthetic policy for {kind}")
        if kind == "mlp" and (not info or info["precision"] != "fp32"):
            raise ValueError("the scaling MLP requires FP32 fitting")
        exported = kind == "mlp" and info.get("scale_applied", False)
        if info and not exported:
            source = hashlib.sha256((root / "teacher.json").read_bytes()).hexdigest()
            if source != info["source"] or info["selected"] != 1:
                raise ValueError("expected matching teacher and scale 1.0")
        if kind == "mlp" and not exported:
            model = from_bc(folder, info["selected"], device="cpu")
        else:
            model.load_state_dict(
                torch.load(folder / "bc.pt", map_location="cpu", weights_only=True)
            )
        if exported:
            expected = info["p"]
        elif info:
            pilot = min(info["pilot"], key=lambda row: abs(row["wins"] - 0.84))
            if pilot["scale"] != info["selected"] or weights(model) != pilot["initial"]:
                raise ValueError("selected policy differs from the recorded pilot")
        else:
            # Early deep-policy bundles included the reference digest without bc.json.
            records = (
                Path(__file__).resolve().parents[1]
                / "results/continuous-2026-12-15/low"
            )
            expected = json.loads((records / f"{kind}-512-93011.json").read_text())[
                "initial_state"
            ]["p"]
    state = model.state_dict()
    actual = digest(state[name].numpy() for name in sorted(state))
    if expected is not None and actual != expected:
        raise ValueError(f"changed policy for {kind}")
    return model.eval(), actual


def setup(kind, *, random_init=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The old fast attention explicitly uses TF32 MMA, independent of the flags.
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if random_init:
        torch.manual_seed(72613)
    root = None if random_init else Path(os.environ.get("RIICHI_SCALING_ROOT", "open"))
    model, initial = initial_model(kind, root)
    model = model.cuda()
    if kind == "mlp":
        return model, initial
    if kind == "transformer":
        model.specialize(
            split_norm=True, fast_attention=False, fast_ffn=True, fuse_norm=True
        )
    else:
        model.specialize()
    return model.pack_for_training(True), initial


def check_states(states, step):
    for key in ("p", "m", "v", "step"):
        if len({s[key] for s in states}) != 1:
            raise RuntimeError(
                f"rank divergence in {key} at Adam step {step}: {states}"
            )
    assert states[0]["step"] == step
    return states[0]


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(cfg, learner, rollout, packed, update):
    rank = dist.get_rank()
    seed = cfg["seed"] + rank * cfg["rank_stride"] + update - 1
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    start = perf_counter()
    if packed is not None:
        packed.refresh_(learner.model)
    buf, pay, count = rollout.collect(seed)
    ids = native.shuffle(count, seed + 800000)
    torch.cuda.synchronize()
    mid = perf_counter()
    loss, drift, num = learner.update(buf, pay, rollout.dealer, ids)
    torch.cuda.synchronize()
    end = perf_counter()

    comm = learner.communication_seconds()
    stats = rollout.e.stats()
    failures = dict(
        errors=int((stats[:, 0] != 0).sum()),
        unsettled=int((stats[:, 1] == 0).sum()),
        bad_matches=int((stats[:, 28] != 1).sum()),
        bad_pay=int((pay.sum(1) != 100000).sum()),
    )
    assert not any(failures.values()), failures
    assert int(stats[:, 2].sum()) == count == num
    hands = int(stats[:, 18:28].sum())
    assert torch.isfinite(loss).all() and float(drift) < 1e-4
    assert (
        torch.isfinite(learner.adv[:count]).all()
        and torch.isfinite(learner.target[:count]).all()
    )
    # Phase A checks finiteness, legal actions and live-row count on the compact buffer.
    metrics = native.metrics(learner, buf, rollout.index[: len(buf)], ids, hands)
    state = summarize(capture_cuda(learner))
    assert len(loss) == 2 * ((max(learner.counts) + MB - 1) // MB)
    return dict(
        rank=rank,
        seed=seed,
        decisions=count,
        hands=hands,
        ticks=len(buf),
        collect_s=mid - start,
        learn_s=end - mid,
        total_s=end - start,
        all_reduce_s=comm,
        all_reduces=learner.calls,
        steps=len(loss),
        loss=float(loss.mean()),
        drift=float(drift),
        finite=True,
        **failures,
        after=state,
        allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        **metrics,
    )


def run(args, t0):
    world, rank = dist.get_world_size(), dist.get_rank()
    assert (
        world == int(os.environ["LOCAL_WORLD_SIZE"])
        and rank == torch.cuda.current_device()
    )
    prop = torch.cuda.get_device_properties(rank)
    cfg = dict(
        model=args.model,
        tables=args.tables,
        world=world,
        warmup=1,
        rounds=args.rounds,
        seed=args.seed,
        rank_stride=10000000,
        epochs=2,
        minibatch=MB,
        lr=3e-5,
        anchor_coef=0.0 if args.model == "mlp" else 0.2,
        tf32=False,
        attention="math" if args.model == "transformer" else None,
        deal="native_red_4p",
        horizon=native.HORIZON,
        noise_chunk=native.CHUNK,
        initialization="random-72613" if args.random_init else "open_ukeire",
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        nccl=torch.cuda.nccl.version(),
        devices=gather(
            dict(
                rank=rank,
                name=prop.name,
                bus=getattr(prop, "pci_bus_id", None),
                sm=[prop.major, prop.minor],
                bytes=prop.total_memory,
            )
        ),
    )
    if all(d["bus"] is not None for d in cfg["devices"]):
        assert len({d["bus"] for d in cfg["devices"]}) == world
    path = args.out / f"{args.model}-w{world}-n{args.tables}.json"
    if path.exists():
        raise FileExistsError(path)
    model, digest = setup(args.model, random_init=args.random_init)
    # Random agents can play past the fitted policies' compact row budget.
    rows_per_table = native.HORIZON if args.random_init else 1024
    learner = ParallelPPO(
        model, args.tables * rows_per_table, lr=cfg["lr"], anchor_coef=cfg["anchor_coef"]
    )
    packed = PackedPolicy(model) if args.model != "transformer" else None
    rollout = native.Rollout(args.tables, packed or model)
    initial = gather(summarize(capture_cuda(learner)))
    previous = check_states(initial, 0)
    assert previous["p"] == digest
    cfg["gradient_bytes"] = learner.fast.grad.nbytes
    data = dict(
        config=cfg, initial=initial, setup_s=gather(perf_counter() - t0), history=[]
    )
    if rank == 0:
        args.out.mkdir(exist_ok=True, parents=True)
        print("ready", cfg, data["setup_s"], flush=True)
    for u in range(1, args.rounds + 2):
        ranks = gather(measure(cfg, learner, rollout, packed, u))
        counts = [r["decisions"] for r in ranks]
        steps = 2 * ((max(counts) + MB - 1) // MB)
        assert counts == learner.counts
        assert learner.calls == (steps if world > 1 else 0)
        after = check_states([r["after"] for r in ranks], previous["step"] + steps)
        assert after["p"] != previous["p"]
        previous = after
        data["history"].append(dict(update=u, warmup=u == 1, ranks=ranks))
        if rank == 0:
            save(path, data)
            seconds = max(r["total_s"] for r in ranks)
            print(
                path.stem,
                u,
                counts,
                round(seconds, 4),
                round(sum(counts) / seconds),
                "d/s",
                steps,
                "steps",
                after["p"][:12],
                "hashes OK",
                flush=True,
            )
    rollout.e.close()


if __name__ == "__main__":
    t0 = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("transformer", "resnet", "mlp"))
    parser.add_argument("tables", type=int, help="tables per rank")
    parser.add_argument(
        "--rounds", type=int, default=5, help="timed rounds after one warmup"
    )
    parser.add_argument("--seed", type=int, default=1540001)
    parser.add_argument(
        "--random-init", action="store_true", help="smoke test without fitted policies"
    )
    parser.add_argument("--out", type=Path, default=Path("raw"))
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.rounds < 400000 or args.tables < 1:
        parser.error("enable assertions and use positive rounds and table count")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        run(args, t0)
    except torch.cuda.OutOfMemoryError:
        print(torch.cuda.memory_summary(), flush=True)
        raise
    finally:
        dist.destroy_process_group()
