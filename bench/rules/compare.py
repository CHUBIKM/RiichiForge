"""Full-match differential replay, then separate diagnostic-free timing."""

import argparse
import ctypes as ct
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np


def explain(out, stats, t, lengths, final):
    bad = np.where(out[:, 0] >= 0)[0]
    print("mismatches", len(bad), Counter(int(x) for x in out[bad, 1]), flush=True)
    for code in np.unique(out[bad, 1]):
        for i in bad[out[bad, 1] == code][:2]:
            k = out[i, 0]
            a = out[i, 2:]
            b = t[i, min(k, lengths[i] - 1)].copy()
            if k == lengths[i]:
                b[10:14] = final[i]
            print(
                i,
                k,
                stats[i, :4],
                t[i, max(k - 5, 0) : k, 4],
                [(j, int(a[j]), int(b[j])) for j in np.flatnonzero(a != b)][:10],
                flush=True,
            )
    return len(bad)


def compare(path, args):
    info = json.loads(path.with_suffix(".json").read_text())
    data = np.load(path)
    t, d, lengths_host, f = (
        np.ascontiguousarray(data[k]) for k in ("trace", "decks", "lengths", "final")
    )
    n, width, _ = t.shape
    cap = d.shape[1]
    assert (
        t.shape == (n, width, 24)
        and d.shape == (n, cap, 136)
        and lengths_host.shape == (n,)
        and f.shape == (n, 4)
    )
    assert all(x.dtype == np.int32 for x in (t, lengths_host, f)) and d.dtype == np.int8
    # Reject a malformed live wall before the native code indexes tiles.
    assert 0 < n <= 16384 and 0 < width <= 4096 and 0 < cap <= 64
    assert ((t[:, 0, 5] >= 0) & (t[:, 0, 5] < 4)).all()
    assert (
        lengths_host.min() > 0
        and lengths_host.max() <= width
        and (d >= 0).all()
        and (d <= 36).all()
    )
    for offset in range(0, n, 512):
        group = d[offset : offset + 512].reshape(-1, 136)
        actual = group[group.any(axis=1)]
        target = np.repeat(
            np.arange(37), [3 if x in (4, 13, 22) else 4 if x < 34 else 1 for x in range(37)]
        )
        assert (np.sort(actual, axis=1) == target).all()
    assert (d[:, 0].any(axis=1)).all()
    seed, expert = int(data["seed"]), int(info["expert"])
    replay = info.get("workload") == "replay"
    teacher = int(expert or info.get("policy") == "uniform")
    tape = np.ascontiguousarray(t[:, :, 4])
    out = np.zeros((n, 26), np.int32)
    stats = np.zeros((n, 32), np.int32)
    print(path, n, "expert", expert, flush=True)
    if args.lib:
        run = ct.CDLL(str(args.lib.resolve())).run
        run.restype = ct.c_double
        run.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]

        def execute(timed):
            return run(
                n,
                args.workers,
                width,
                cap,
                seed,
                teacher,
                *(a.ctypes.data for a in (d, t, lengths_host, f, out, stats)),
                timed,
                tape.ctypes.data if replay else None,
            )
    else:
        import torch
        from mahjong.rl.cuda_arena import CudaArena

        arena = CudaArena(n, rules="mahjax_red_4p")

        def gpu(a):
            return torch.from_numpy(a).to(arena.device)

        walls, trace, lengths, final, report = map(gpu, (d, t, lengths_host, f, out))
        actions = gpu(tape)
        first = walls[:, 0].contiguous()
        dealer = trace[:, 0, 5].contiguous()

        def execute(timed):
            arena.reset(seed, policy=False, deck=first, dealer=dealer)
            torch.cuda.synchronize()
            start = time.perf_counter()
            if timed and replay:
                arena._launch("replay_matches", arena.state, n, walls, cap, actions, width)
            elif timed:
                arena._launch("timed_matches", arena.state, n, walls, cap)
            else:
                arena._launch(
                    "check_matches",
                    arena.state,
                    n,
                    walls,
                    cap,
                    trace,
                    width,
                    lengths,
                    final,
                    report,
                    teacher,
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            stats[:] = arena.stats().cpu().numpy()
            if not timed:
                out[:] = report.cpu().numpy()
            return elapsed

    execute(0)
    bad = explain(out, stats, t, lengths_host, f)
    record = dict(
        file=path.name,
        n=n,
        steps=int(lengths_host.sum()),
        expert=bool(expert),
        seed=seed,
        workload=info.get("workload", "online"),
        policy=info.get("policy", "rule" if expert else "mixed"),
        mismatches=bad,
        workers=args.workers if args.lib else None,
        backend="cpu" if args.lib else "cuda",
        hands=int(stats[:, 3].sum()),
        reasons=stats[:, 18:28].sum(0).tolist(),
    )
    active = np.arange(width)[None, :] < lengths_host[:, None]
    record["actions"] = np.bincount(t[:, :, 4][active], minlength=87).tolist()
    if not bad:
        assert record["hands"] == info["hands"]
        np.testing.assert_array_equal(stats[:, 2], lengths_host)
        np.testing.assert_array_equal(stats[:, 6:10], f * 100)
        priority = (np.arange(4)[None, :] - t[:, 0, 5:6]) % 4
        ranks = np.argsort(np.argsort(-f * 4 + priority, axis=1), axis=1)
        np.testing.assert_array_equal(stats[:, 10:14], ranks)
        np.testing.assert_array_equal(stats[:, 14:18], f - 250)
        record["ranks_checked"] = True
    if (replay or not teacher) and not bad and args.repeat:
        samples = []
        for _ in range(args.repeat + 1):
            samples.append(execute(1))
            assert (stats[:, 0] == 0).all() and (stats[:, 1] == 1).all()
            np.testing.assert_array_equal(stats[:, 2], lengths_host)
            np.testing.assert_array_equal(stats[:, 6:10], f * 100)
        rate = int(lengths_host.sum()) / np.median(samples[1:])
        record.update(times=samples[1:], actions_per_s=rate, ratio=rate / info["actions_per_s"])
    if not args.lib:
        arena.close()
    print({k: v for k, v in record.items() if k != "actions"}, flush=True)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / (path.stem + ".json")).write_text(json.dumps(record, indent=2))
        if bad:
            np.savez_compressed(args.out / (path.stem + ".npz"), out=out, stats=stats)
    return bad


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--lib", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    raise SystemExit(int(sum(compare(path, args) for path in args.files) > 0))
