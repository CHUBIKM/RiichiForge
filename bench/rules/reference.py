"""Emit a reproducible MahJax red_4p/half reference and time the uninstrumented policy."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import mahjax
import numpy as np


def pick(st, lane, tick, seed):
    """All 87 actions participate. Alternate uniform, call-heavy and win-first tables."""
    x = (
        j.uint32(lane) * j.uint32(0x9E3779B9)
        + j.uint32(tick) * j.uint32(0x85EBCA6B)
        + j.uint32(seed)
    )
    x = (x ^ (x >> 16)) * j.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * j.uint32(0x846CA68B)
    x = x ^ (x >> 16)
    a = st.legal_action_mask
    kth = (x % j.sum(a, dtype=j.uint32)).astype(j.int32)
    action = j.argmax(j.cumsum(a) > kth).astype(j.int32)
    hot = lane % 4
    # Keep uniform tables, including passing a winning tile.
    action = j.where((hot == 2) & a[77], 77, action)
    action = j.where((hot > 0) & a[72], 72, action)
    action = j.where((hot > 0) & a[74], 74, action)
    action = j.where((hot > 0) & a[73], 73, action)
    return action


def view(s, action):
    p, r = s.players, s.round_state
    mask = j.packbits(j.pad(s.legal_action_mask, (0, 9)), bitorder="little")
    hand = j.pad(p.hand_with_red[s.current_player].astype(j.uint32), (0, 3)).reshape(4, 10)
    words = (hand << (3 * j.arange(10, dtype=j.uint32))).sum(1, dtype=j.uint32)
    flags = j.stack((p.riichi, p.riichi_declared, p.double_riichi, p.ippatsu)).reshape(-1)
    return j.concatenate(
        [
            jax.lax.bitcast_convert_type(mask.reshape(3, 4), j.int32),
            j.stack(
                [
                    s.current_player,
                    action,
                    r.dealer,
                    r.round,
                    r.honba,
                    r.kyotaku,
                    r.next_deck_ix - r.last_deck_ix + 1,
                ]
            ),
            r.score,
            words.astype(j.int32),
            j.array([j.sum(flags.astype(j.int32) << j.arange(16))]),
            r.dora_indicators.astype(j.int32),
        ]
    ).astype(j.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=75039)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=5)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--expert", action="store_true")
    group.add_argument("--uniform", action="store_true")
    p.add_argument("--replay", action="store_true", help="time pre-recorded action IDs only")
    args = p.parse_args()
    assert jax.default_backend() == "gpu" and mahjax.__version__ == "0.3.4"
    env = mahjax.make("red_4p", round_mode="half", round_end="auto", observe_type="dict")
    n = args.n
    keys = jax.random.split(jax.random.PRNGKey(args.seed), n)
    states = jax.block_until_ready(jax.jit(jax.vmap(env.init))(keys))
    lanes = j.arange(n)

    def step(carry):
        st, k, t = carry
        ks = jax.vmap(jax.random.split)(k)
        if args.uniform:
            a = jax.vmap(lambda key, mask: jax.random.categorical(key, j.where(mask, 0.0, -j.inf)))(
                ks[:, 0], st.legal_action_mask
            ).astype(j.int32)
        elif args.expert:
            a = jax.vmap(mahjax.rule_based_player)(st, ks[:, 0])
        else:
            a = jax.vmap(pick, in_axes=(0, 0, None, None))(st, lanes, t, args.seed)
        next_state = jax.vmap(env.step)(st, a, ks[:, 1])
        return (next_state, ks[:, 0], t + 1), a

    def snapshot(c, _):
        (s, k, t), a = step(c)
        r = s.round_state
        return (s, k, t), (
            jax.vmap(view)(c[0], a),
            r.deck,
            (r.round_step == 0) & ~s.terminated,
            s.terminated,
        )

    @jax.jit
    def chunk(carry):
        return jax.lax.scan(snapshot, carry, None, length=128)

    @jax.jit
    def run(initial):
        return jax.lax.while_loop(
            lambda c: (c[2] < 4096) & ~j.all(c[0].terminated), lambda c: step(c)[0], initial
        )

    first = (states, keys, j.int32(0))
    c = first
    chunks = []
    lengths = np.zeros(n, np.int32)
    deck = np.zeros((n, 64, 136), np.int8)
    deck[:, 0] = np.asarray(states.round_state.deck)
    number = np.zeros(n, np.int32)
    start = time.perf_counter()
    for offset in range(0, 4096, 128):
        c, (trace, walls, changed, terminal) = jax.device_get(chunk(c))
        # Retain JAX state for the next block. Records are diagnostic only.
        c = jax.device_put(c)
        chunks.append(trace)
        for t in range(len(trace)):
            ix = np.flatnonzero(changed[t])
            number[ix] += 1
            deck[ix, number[ix]] = walls[t, ix]
            lengths[terminal[t] & (lengths == 0)] = offset + t + 1
        if np.all(lengths):
            break
    assert np.all(lengths)
    trace = np.concatenate(chunks)[: lengths.max()].transpose(1, 0, 2).copy()
    final = np.asarray(c[0].round_state.score).astype(np.int32)
    print(
        "trace", n, len(chunks), int(lengths.sum()), float(time.perf_counter() - start), flush=True
    )
    # Terminal states in the dense matrix are not counted as steps.
    info = dict(
        n=n,
        seed=args.seed,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        version=mahjax.__version__,
        expert=args.expert,
        policy="uniform" if args.uniform else "rule" if args.expert else "mixed",
        workload="replay" if args.replay else "online",
        steps=int(lengths.sum()),
        ticks=int(lengths.max()),
        hands=int((number + 1).sum()),
    )
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        trace=trace,
        decks=deck,
        lengths=lengths,
        final=final,
        seed=args.seed,
    )
    if args.repeat:
        if args.replay:
            # The policy and recording are out of scope. Advance the unmodified env
            # with the same key sequence as the reference, including round changes.
            @jax.jit
            def replay(initial, tape):
                def apply(carry, a):
                    s, k = carry
                    ks = jax.vmap(jax.random.split)(k)
                    return (jax.vmap(env.step)(s, a, ks[:, 1]), ks[:, 0]), None

                return jax.lax.scan(apply, initial, tape)[0]

            tape = jax.block_until_ready(jax.device_put(np.ascontiguousarray(trace[:, :, 4].T)))

            def execute():
                return jax.block_until_ready(replay((states, keys), tape))
        else:

            def execute():
                return jax.block_until_ready(run(first))

        res = execute()
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            res = execute()
            samples.append(time.perf_counter() - start)
        assert np.all(np.asarray(res[0].terminated))
        np.testing.assert_array_equal(res[0].round_state.score, final)
        np.testing.assert_array_equal(res[0].step_count, lengths)
        info.update(times=samples, actions_per_s=int(lengths.sum()) / float(np.median(samples)))
    args.out.write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    main()
