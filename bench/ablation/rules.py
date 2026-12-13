"""Ablate two rule algorithms and the replay launch cadence on matched walls."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import torch

from mahjong.rl import cuda_arena as ca

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = {"full": "", "general_agari": "GENERAL_AGARI", "enumerate_waits": "ENUMERATE_WAITS"}


@contextmanager
def sources(mode):
    # Keep production sources, defaults and cache keys intact. All three images
    # are compiled from the checkout with the same driver, wrapper and options.
    with TemporaryDirectory() as path:
        dst = Path(path)
        for name in ("include", "src"):
            (dst / name).symlink_to(ROOT / name, target_is_directory=True)
        for f in ca._DEVICE.glob("*.cuh"):
            shutil.copy(f, dst / ("original_hand.cuh" if f.name == "hand.cuh" else f.name))
        shutil.copy(HERE / "rule_controls.cuh", dst / "hand.cuh")
        prefix = "#define " + ARMS[mode] + " 1\n" if ARMS[mode] else ""
        (dst / "arena.cu").write_text(
            prefix + (ca._DEVICE / "arena.cu").read_text() + "\n" + (HERE / "chunk.cu").read_text()
        )
        ca._rules_image.cache_clear()
        try:
            with patch.object(ca, "_DEVICE", dst):
                yield
        finally:
            ca._rules_image.cache_clear()


def run(path, repeats):
    with np.load(path, allow_pickle=False) as data:
        d, t, lengths, final = [
            np.ascontiguousarray(data[k]) for k in ("decks", "trace", "lengths", "final")
        ]
        seed = int(data["seed"])
    n, width, _ = t.shape
    assert t.shape == (n, width, 24) and 0 < n <= 16384 and 0 < width <= 4096
    assert d.shape == (n, 64, 136) and d.dtype == np.int8
    assert (
        lengths.shape == (n,)
        and lengths.min() > 0
        and lengths.max() == width
        and final.shape == (n, 4)
    )
    assert all(x.dtype == np.int32 for x in (t, lengths, final))
    assert d[:, 0].any(axis=1).all()
    target = np.repeat(
        np.arange(37), [3 if i in (4, 13, 22) else 4 if i < 34 else 1 for i in range(37)]
    )
    assert (np.sort(d[d.any(axis=2)], axis=1) == target).all()
    walls, trace, lens, end = [torch.from_numpy(a).cuda() for a in (d, t, lengths, final)]
    actions = trace[:, :, 4].contiguous()
    first = walls[:, 0].contiguous()
    dealers = trace[:, 0, 5].contiguous()
    arms = {k: (k, width) for k in ARMS}
    arms.update({f"chunk_{size}": ("full", size) for size in (1, 8, 64)})
    record = dict(
        file=path.name,
        seed=seed,
        n=n,
        width=width,
        decisions=int(lengths.sum()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        runs=[],
        checks={},
    )
    with ExitStack() as stack:
        engines = {}
        expected = None
        for mode in ARMS:
            with sources(mode):
                env = stack.enter_context(ca.CudaArena(n, rules="mahjax_red_4p"))
            engines[mode] = env
            env.reset(seed, policy=False, deck=first, dealer=dealers)
            report = torch.zeros((n, 26), device="cuda", dtype=torch.int32)
            env._launch(
                "check_matches", env.state, n, walls, 64, trace, width, lens, end, report, 1
            )
            a = env.stats().cpu().numpy()
            diff = report[:, 0].cpu().numpy()
            bad = np.where(diff >= 0)[0]
            if len(bad):
                raise RuntimeError(
                    f"{mode} mismatched {len(bad)} lanes, first: {bad[0]} step {diff[bad[0]]}"
                )
            assert (a[:, 0] == 0).all() and (a[:, 1] == 1).all()
            np.testing.assert_array_equal(a[:, 2], lengths)
            np.testing.assert_array_equal(a[:, 6:10], final * 100)
            if expected is None:
                expected = a
                record.update(hands=int(a[:, 3].sum()), reasons=a[:, 18:28].sum(axis=0).tolist())
            np.testing.assert_array_equal(a, expected)
            record["checks"][mode] = dict(
                mismatches=0, stats=hashlib.sha256(a.tobytes()).hexdigest()
            )
        ordered = list(arms)
        random.Random(seed).shuffle(ordered)
        for repeat in range(-1, repeats):
            for arm in ordered:
                mode, chunk = arms[arm]
                env = engines[mode]
                env.reset(seed, policy=False, deck=first, dealer=dealers)
                start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                start.record()
                for step in range(0, width, chunk):
                    env._launch(
                        "replay_until",
                        env.state,
                        n,
                        walls,
                        64,
                        actions,
                        width,
                        min(step + chunk, width),
                    )
                finish.record()
                finish.synchronize()
                seconds = time.perf_counter() - t0
                result = env.stats().cpu().numpy()
                np.testing.assert_array_equal(result, expected)
                if repeat >= 0:
                    record["runs"].append(
                        dict(
                            arm=arm,
                            trial=repeat,
                            seconds=seconds,
                            ms=start.elapsed_time(finish),
                            launches=(width + chunk - 1) // chunk,
                            stats=hashlib.sha256(result.tobytes()).hexdigest(),
                        )
                    )
            ordered = ordered[1:] + ordered[:1]
            print(path.name, repeat, flush=True)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--repeat", type=int, default=6)
    p.add_argument("--compile", choices=ARMS)
    args = p.parse_args()
    if not __debug__:
        p.error("assertions required")
    if args.compile:
        with sources(args.compile):
            print(args.compile, len(ca._rules_image(120, "mahjax_red_4p")))
    else:
        if not args.files or not args.out or args.repeat < 1:
            p.error("missing files, --out or trials")
        results = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cases=[])
        for f in args.files:
            results["cases"].append(run(f, args.repeat))
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False))
