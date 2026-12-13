"""Time complete Tenhou games from prevalidated walls and actions, without replay instrumentation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from validate import validate_input

WIDTH = 16384
SEED = 20261213


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def load(data, exact):
    # Check the recorded 87-bit traces once before extracting the legal IDs.
    frozen = Path(__file__).resolve().parents[1] / "results/tenhou-2026-12-13"
    control = json.loads((frozen / "cpu.json").read_text())
    source = json.loads((data / "summary.json").read_text())
    # The original cohort predates the optional reverse-fill sensitivity test.
    assert source.pop("reverse_fill", False) is False
    assert source == json.loads((frozen / "summary.json").read_text())
    reports = [np.load(exact / f"{k}.npy") for k in ("cpu", "cuda", "mahjax")]
    assert all(digest(r) == control["report_sha256"] for r in reports)
    ids, walls, acts, rows, finals = [], [], [], [], []
    h = hashlib.sha256()
    hand_base = action_base = 0
    for p in sorted(data.glob("part-*.npz")):
        with np.load(p) as part, np.load(exact / ("trace-" + p.name)) as log:
            off, deck, meta, _ = validate_input(part)
            spans, steps = log["spans"], log["steps"]
            assert len(spans) == len(off) and spans[0] == 0 and spans[-1] == len(steps)
            assert steps.shape == (len(steps), 4) and steps.dtype == np.int32
            assert np.all(np.diff(spans) > 0)
            h.update(steps)
            ids.extend(part["ids"].tolist())
            walls.append(deck)
            acts.append((steps[:, 3] & 127).astype(np.uint8))
            rows.append(
                np.stack(
                    (
                        off[:-1] + hand_base,
                        off[1:] + hand_base,
                        spans[:-1] + action_base,
                        spans[1:] + action_base,
                    ),
                    axis=1,
                )
            )
            hand_base += len(deck)
            action_base += len(steps)
            points = meta[off[1:] - 1, 8:12].copy()
            # Remaining sticks after a terminal draw go to first place.
            points[np.arange(len(points)), points.argmax(1)] += 100000 - points.sum(
                1
            ).astype(np.int32)
            finals.append(points)
    decks, actions, index, points = map(np.concatenate, (walls, acts, rows, finals))
    assert h.hexdigest() == control["prompt_sha256"]
    assert (
        hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        == control["cohort_sha256"]
    )
    assert len(ids) == len(set(ids)) == control["n"] == len(index)
    assert len(actions) == control["prompts"] and len(decks) == control["hands"]
    assert actions.max() <= 85 and index.dtype == np.int32
    expected = np.column_stack(
        (
            np.zeros(len(ids), np.int32),
            index[:, 3] - index[:, 2],
            index[:, 1] - index[:, 0],
            points,
        )
    )
    np.testing.assert_array_equal(expected[:, 1:3], reports[0][:, [2, 1]])
    stamp = {
        k: digest(v)
        for k, v in zip(
            ("decks", "actions", "index", "expected"), (decks, actions, index, expected)
        )
    }
    stamp.update(cohort=control["cohort_sha256"], prompts=control["prompt_sha256"])
    return decks, actions, index, expected, stamp


def plans(lengths, repeat):
    """Identical permutations for all backends. No duplication or padding in the denominator."""
    n = len(lengths)
    rng = np.random.default_rng(SEED)
    for trial in range(repeat):
        perm = rng.permutation(n).astype(np.int32)
        # Prefixes are nested subsets for the small-batch sweep.
        for k in (512, 4096):
            yield trial, "scale", perm[:k]
        ordered = perm[np.argsort(lengths[perm], kind="stable")]
        pair = [("random", perm), ("sorted", ordered)]
        if trial % 2:
            pair.reverse()
        for name, lanes in pair:
            yield trial, name, lanes


def jax_backend(decks, actions, *_):
    from unittest.mock import patch
    import jax
    import jax.numpy as j
    import mahjax
    from mahjax.common import logic
    from upstream import assets

    assert jax.default_backend() == "gpu" and mahjax.__version__ == "0.3.4"
    env = mahjax.make(
        "red_4p", round_mode="half", round_end="auto", observe_type="dict"
    )
    walls, moves = jax.block_until_ready(jax.device_put((decks, actions)))

    def init(deck):
        s = logic._make_state(env.State, current_player=j.int8(0))
        return logic._init_for_next_round_from_prepared(
            s, assets(s, deck, env.game_config), env.game_config
        )

    @jax.jit
    def play(ix, walls, moves):
        first, stop, base, limit = ix.T
        s = jax.vmap(init)(walls[first])
        zeros = j.zeros_like(first)
        ticks = (limit - base).max()

        def step(c):
            st, t, num, bad = c
            a = moves[j.minimum(base + t, limit - 1)].astype(j.int32)
            next_wall = walls[j.minimum(first + num + 1, stop - 1)]
            live = ~st.terminated
            legal = j.take_along_axis(st.legal_action_mask, a[:, None], axis=1)[:, 0]
            bad |= live & (~legal | (base + t >= limit))
            nxt = jax.vmap(env.step)(st, a, next_wall)
            end = live & ((nxt.round_state.round_step == 0) | nxt.terminated)
            return nxt, t + 1, num + j.int32(end), bad

        state, _, num, bad = jax.lax.while_loop(
            lambda c: c[1] < ticks,
            step,
            (s, j.int32(0), zeros, j.zeros_like(first, dtype=bool)),
        )
        return j.column_stack(
            (
                j.int32(bad | ~state.terminated),
                state.step_count,
                num,
                state.round_state.score * 100,
            )
        )

    def measure(ix):
        idx = jax.device_put(ix).block_until_ready()
        with patch.object(logic, "_prepare_next_round_assets", assets):
            start = perf_counter()
            result = play(idx, walls, moves).block_until_ready()
            elapsed = perf_counter() - start
        return elapsed, np.asarray(result)

    return measure, dict(
        jax=jax.__version__,
        mahjax=mahjax.__version__,
        device=jax.devices()[0].device_kind,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("exact", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["cpu", "cuda", "mahjax"], required=True)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--threads", type=int, choices=(32, 64, 128), default=64)
    args = p.parse_args()
    if not __debug__ or args.repeat < 1:
        raise SystemExit("Enable checks and supply a positive repetition count")
    decks, actions, index, expected, stamp = load(args.data, args.exact)
    if args.backend == "mahjax":
        build = jax_backend
    else:
        from speed_native import native_backend

        build = native_backend
    measure, info = build(decks, actions, args)
    info.update(
        backend=args.backend,
        job=os.environ.get("SLURM_JOB_ID"),
        python=platform.python_version(),
        numpy=np.__version__,
        seed=SEED,
        width=WIDTH,
        repeat=args.repeat,
        inputs=stamp,
    )
    info["hardware"] = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    print(info, flush=True)
    rows = []
    warmed = set()
    for trial, schedule, order in plans(expected[:, 1], args.repeat):
        for k in range(0, len(order), WIDTH):
            ids = order[k : k + WIDTH]
            ix = np.ascontiguousarray(index[ids])
            ref = expected[ids]
            if len(ids) not in warmed:
                sec, out = measure(ix)
                np.testing.assert_array_equal(out, ref)
                print("warm", len(ids), round(sec, 4), flush=True)
                warmed.add(len(ids))
            sec, out = measure(ix)
            np.testing.assert_array_equal(out, ref)
            rows.append(
                dict(
                    trial=trial,
                    order=schedule,
                    offset=k,
                    n=len(ids),
                    prompts=int(ref[:, 1].sum()),
                    hands=int(ref[:, 2].sum()),
                    longest=int(ref[:, 1].max()),
                    batch=digest(ix),
                    result=digest(out),
                    seconds=sec,
                )
            )
        print(
            trial,
            schedule,
            len(order),
            round(
                sum(
                    r["seconds"]
                    for r in rows
                    if r["trial"] == trial
                    and r["order"] == schedule
                    and (schedule != "scale" or r["n"] == len(order))
                ),
                5,
            ),
            flush=True,
        )
        args.out.with_suffix(".tmp").write_text(
            json.dumps(dict(info=info, batches=rows), indent=2) + "\n"
        )
    args.out.with_suffix(".tmp").replace(args.out)


if __name__ == "__main__":
    main()
