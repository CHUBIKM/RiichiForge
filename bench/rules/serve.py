"""Latency of the documented vector API and a frozen native actor on a single GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import time

import numpy as np
import torch

import riichiforge as rf
from mahjong.rl.public_policy import load_public_policy


def summarize(samples):
    return dict(
        samples=len(samples),
        mean_us=float(np.mean(samples)),
        **{f"p{p}_us": float(np.percentile(samples, p)) for p in (50, 95, 99)},
    )


def telemetry():
    # Sample only the allocated GPU. The driver's utilization counter has a
    # rolling window. Report it as descriptive telemetry, never as SM occupancy.
    uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if uuid is None or not shutil.which("nvidia-smi"):
        return None
    # PyTorch returns the bare CUDA UUID. nvidia-smi requires the GPU- prefix.
    gpu = "GPU-" + str(uuid).removeprefix("GPU-")
    return subprocess.Popen(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
            "-lms",
            "200",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def end_telemetry(proc):
    if proc is None:
        return None
    proc.terminate()
    out, err = proc.communicate()
    rows = []
    for line in out.splitlines():
        try:
            values = [float(x) for x in line.split(",")]
        except ValueError:
            continue
        if len(values) == 3:
            rows.append(values)
    if not rows:
        return dict(unavailable=err[:140] or out[:140])
    u, m, p = np.array(rows).T
    return dict(
        samples=len(u),
        mean_gpu_busy_pct=float(u.mean()),
        peak_device_mib=float(m.max()),
        mean_board_w=float(p.mean()),
    )


@torch.inference_mode()
def measure(actor, style, batch, backend, steps, warmup, seed, workers):
    cuda = backend == "cuda"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    style = style.expand(batch, 3).contiguous()

    def expand(env):
        p = env.policy_inputs()
        if not cuda:
            p = {k: torch.from_numpy(x).cuda() for k, x in p.items()}
        return p

    def choose(p):
        logits = actor(
            p["observation"],
            style,
            p["candidates"],
            p["mask"],
            p["context"],
            compute_aux=False,
            compute_value=False,
        )["candidate_logits"]
        ids = p["action_ids"]
        best = ids.gather(1, logits.argmax(1, keepdim=True)).flatten()
        return torch.where((ids == 73).any(1), 73, torch.where((ids == 74).any(1), 74, best))

    def tick():
        acts = choose(expand(env))
        _, _, t, u, info = env.step(acts if cuda else acts.cpu().numpy())
        return t, u, info["error"], acts

    start = time.perf_counter()
    with rf.make(
        "red_4p",
        num_envs=batch,
        device=backend,
        auto_reset=True,
        workers=1 if cuda else min(workers, batch),
    ) as env:
        env.reset(seed)
        torch.cuda.synchronize()
        init = time.perf_counter() - start
        for _ in range(warmup):
            tick()
        # Inference only, with pre-encoded inputs. Synchronize each call.
        p = expand(env)
        torch.cuda.synchronize()
        inference = []
        for _ in range(steps):
            t = time.perf_counter_ns()
            choose(p)
            torch.cuda.synchronize()
            inference.append((time.perf_counter_ns() - t) / 1000)
        # Complete public API latency on changing states. No logging or device
        # to host result inspection inside the timed step.
        env.reset(seed)
        torch.cuda.synchronize()
        times = []
        terminal = 0
        trace = hashlib.sha256()
        for _ in range(steps):
            t = time.perf_counter_ns()
            done, bad, error, acts = tick()
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - t) / 1000)
            assert not bad.any() and not error.any()
            terminal += int(done.sum())
            trace.update(acts.cpu().numpy().astype(np.int8).tobytes())
        # Sustained run with only one host fence at the end.
        env.reset(seed)
        flags = (
            torch.zeros(batch, dtype=torch.bool, device=backend) if cuda else np.zeros(batch, bool)
        )
        proc = telemetry()
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            for _ in range(steps):
                _, bad, _, _ = tick()
                flags |= bad
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        finally:
            utilization = end_telemetry(proc)
        assert not flags.any()
        return dict(
            backend=backend,
            batch=batch,
            init_s=init,
            seed=seed,
            ticks=steps,
            complete_games=terminal,
            actions=trace.hexdigest(),
            actor=summarize(inference),
            step=summarize(times),
            sustained_s=seconds,
            decisions_per_s=batch * steps / seconds,
            telemetry=utilization,
            peak_torch_mib=torch.cuda.max_memory_allocated() / 2**20,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 32, 512, 4096])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=891211)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    actor, meta = load_public_policy(a.policy, expected_rules="mahjax_red_4p")
    actor = actor.eval().cuda()
    style = torch.tensor([meta["config"]["style"]], dtype=torch.float32, device="cuda")
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        warmup=64,
        policy=hashlib.sha256(a.policy.read_bytes()).hexdigest(),
        workers=a.workers,
        updates=meta["training_updates"],
        config=meta["config"],
        contract=meta["environment"],
        rows=[],
    )
    for i, batch in enumerate(a.batches):
        rows = []
        for backend in ("cpu", "cuda") if i % 2 == 0 else ("cuda", "cpu"):
            row = measure(actor, style, batch, backend, a.steps, 64, a.seed, a.workers)
            print(row, flush=True)
            result["rows"].append(row)
            rows.append(row)
            a.out.write_text(json.dumps(result, indent=2))
        if rows[0]["actions"] != rows[1]["actions"]:
            raise RuntimeError(f"backend action sequences diverged at batch {batch}")
    result["complete"] = True
    a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
