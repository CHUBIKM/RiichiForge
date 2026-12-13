"""Replay a prepared cohort. Keep row-level diagnostics private."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

REASONS = (
    "pass",
    "state",
    "round_header",
    "start_points",
    "reaction_source",
    "turn",
    "draw",
    "illegal",
    "unconsumed",
    "termination",
    "payment",
    "outcome",
    "prompt",
)
FIELDS = ["offsets", "decks", "meta", "tape"]


def validate_input(data):
    offsets, decks, meta, tape = [data[k] for k in FIELDS]
    assert (
        offsets.dtype == meta.dtype == np.int32
        and decks.dtype == np.int8
        and tape.dtype == np.uint8
    )
    assert offsets.ndim == 1 and len(offsets) > 1 and offsets[0] == 0
    assert (np.diff(offsets) > 0).all() and offsets[-1] == len(meta)
    assert decks.shape == (len(meta), 136) and meta.shape == (len(meta), 20)
    assert tape.shape == (len(tape), 4) and len(tape) < 2**29
    assert ((decks >= 0) & (decks < 37)).all()
    from prepare import COUNTS

    assert (np.sort(decks, axis=1) == np.repeat(np.arange(37), COUNTS)).all()
    assert (meta[:, 19] > 0).all() and (meta[:, 18] >= 0).all()
    assert np.array_equal(
        np.cumsum(meta[:, 19]), meta[:, 18].astype(np.int64) + meta[:, 19]
    )
    assert meta[-1, 18] + meta[-1, 19] == len(tape)
    assert all(a.flags.c_contiguous for a in (offsets, decks, meta, tape))
    return offsets, decks, meta, tape


def cpu(workers):
    run = ct.CDLL(str(Path("xgpu/tenhou.so").resolve())).tenhou_replay
    run.restype = None
    run.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 7

    def play(arrays, spans=None):
        n = len(arrays[0]) - 1
        out = np.zeros((n, 8), np.int32)
        steps = None if spans is None else np.empty((spans[-1], 4), np.int32)
        if spans is None:
            spans = np.zeros(n + 1, np.int32)
        run(
            n,
            workers,
            *(a.ctypes.data for a in (*arrays, out)),
            spans.ctypes.data,
            None if steps is None else steps.ctypes.data,
        )
        return out, steps

    return play


def cuda():
    import torch
    from mahjong.rl.cuda_arena import CudaArena

    class ReplayArena(CudaArena):
        _extra_source = b"\n" + Path(__file__).with_name("replay.cuh").read_bytes()

    arena = ReplayArena(4096, rules="mahjax_red_4p")

    def play(arrays, spans=None):
        n = len(arrays[0]) - 1
        assert n <= arena.n
        v = [torch.from_numpy(a).cuda() for a in arrays]
        out = torch.zeros((n, 8), dtype=torch.int32, device="cuda")
        lengths = (
            torch.zeros(n + 1, dtype=torch.int32, device="cuda")
            if spans is None
            else torch.from_numpy(spans).cuda()
        )
        steps = (
            None
            if spans is None
            else torch.empty((int(spans[-1]), 4), dtype=torch.int32, device="cuda")
        )
        arena._launch(
            "tenhou_replay",
            arena.state,
            n,
            *v,
            out,
            lengths,
            ct.c_void_p() if steps is None else steps,
            n=n,
        )
        return out.cpu().numpy(), None if steps is None else steps.cpu().numpy()

    return play


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=("cpu", "cuda", "mahjax"), default="cpu")
    p.add_argument("--parts", type=int)
    p.add_argument("--normalize", action="store_true")
    p.add_argument(
        "--exact", action="store_true", help="record CPU prompts or check against them"
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python checks enabled")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.root / "summary.json").read_text())
    paths = sorted(args.root.glob("part-*.npz"))[: args.parts]
    if args.backend == "mahjax":
        from upstream import mahjax_runner

        play = mahjax_runner()
    elif args.backend == "cuda":
        play = cuda()
    else:
        play = cpu(int(os.getenv("SLURM_CPUS_PER_TASK", "1")))
    rows, ids, expected = [], [], []
    notes = Counter()
    combined = []
    references, lengths = [], []
    trace_digest = hashlib.sha256()
    hand_base = tape_base = 0
    for path in paths:
        with np.load(path) as data:
            arrays = validate_input(data)
            if args.normalize:
                from normalize import normalize

                arrays, stats = normalize(arrays)
                notes.update(stats)
            trace_path = args.out / ("trace-" + path.name)
            spans = reference = None
            if args.exact and args.backend != "cpu":
                with np.load(trace_path) as saved:
                    spans, reference = saved["spans"], saved["steps"]
                assert spans.dtype == np.int32 and spans.shape == arrays[0].shape
                assert spans[0] == 0 and np.all(np.diff(spans) > 0)
                assert reference.shape == (spans[-1], 4) and reference.dtype == np.int32
                assert len(reference) < 2**29
                trace_digest.update(reference)
            if args.backend == "mahjax":
                if args.exact:
                    lengths.append(np.diff(spans))
                    references.append(reference)
                off, decks, meta, tape = arrays
                meta[:, 18] += tape_base
                combined.append((off[1:] + hand_base, decks, meta, tape))
                hand_base += len(meta)
                tape_base += len(tape)
                expected.extend(np.diff(off))
                ids.extend(data["ids"].tolist())
                continue
            out, steps = play(arrays, spans)
            if args.exact and args.backend == "cpu":
                assert not out[:, 0].any()
                spans = np.cumsum(np.r_[0, out[:, 2]], dtype=np.int32)
                again, steps = play(arrays, spans)
                np.testing.assert_array_equal(out, again)
                np.savez(trace_path, spans=spans, steps=steps)
                trace_digest.update(steps)
            if args.exact and args.backend == "cuda":
                np.testing.assert_array_equal(out[:, 2], np.diff(spans))
                np.testing.assert_array_equal(steps, reference)
            assert out.shape == (len(data["ids"]), 8)
            rows.append(out)
            ids.extend(data["ids"].tolist())
            expected.extend(np.diff(arrays[0]))
        print(path.stem, len(ids), dict(Counter(out[:, 0].tolist())), flush=True)
    if combined:
        off, decks, meta, tape = [np.concatenate(column) for column in zip(*combined)]
        combined.clear()
        expected_trace = None
        if args.exact:
            expected_trace = (
                np.cumsum(np.r_[0, np.concatenate(lengths)], dtype=np.int32),
                np.concatenate(references),
            )
            references.clear()
        rows.append(play((np.r_[np.int32(0), off], decks, meta, tape), expected_trace))
    report = np.vstack(rows)
    digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if not args.parts:
        assert len(paths) == summary["parts"] and len(ids) == summary["parsed"]
        if not summary["errors"]:
            assert digest == summary["cohort_sha256"]
    passed = report[:, 0] == 0
    assert (report[passed, 1] == np.array(expected)[passed]).all()
    np.save(args.out / f"{args.backend}.npy", report)
    result = dict(
        normalization=dict(notes),
        backend=args.backend,
        job=os.getenv("SLURM_JOB_ID"),
        n=len(report),
        cohort_sha256=digest,
        passed=int(passed.sum()),
        hands=int(report[:, 1].sum()),
        passed_game_hands=int(report[passed, 1].sum()),
        prompts=int(report[:, 2].sum()),
        passes=int(report[:, 3].sum()),
        confirmations=int(report[:, 7].sum()),
        report_sha256=hashlib.sha256(report.tobytes()).hexdigest(),
        outcomes={REASONS[k]: v for k, v in Counter(report[:, 0].tolist()).items()},
    )
    if args.exact:
        assert passed.all()
        result["prompt_sha256"] = trace_digest.hexdigest()
    print(result)
    (args.out / f"{args.backend}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
