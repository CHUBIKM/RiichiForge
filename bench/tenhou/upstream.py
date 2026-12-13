"""MahJax 0.3.4 on the same MJAI tapes. Replace only the random deal provider."""

from unittest.mock import patch

import jax
import jax.numpy as j
import mahjax
import numpy as np
from mahjax.common import logic


def assets(state, deck, game_config):
    """env.step receives the next wall instead of a PRNG key for this benchmark."""
    assert deck.shape == (136,) and game_config.enable_ura_dora
    hand = logic._deal_hands(deck, 4)
    can_win = logic.v_can_win(jax.vmap(logic.Hand.to_34)(hand), logic.TILE_RANGE)
    hidden = j.full(5, -1, j.int8)
    return deck, hidden.at[0].set(deck[9]), hidden.at[0].set(deck[8]), hand, can_win


def mahjax_runner():
    assert mahjax.__version__ == "0.3.4" and jax.default_backend() == "gpu"
    env = mahjax.make(
        "red_4p", round_mode="half", round_end="auto", observe_type="dict"
    )
    print(mahjax.__version__, jax.__version__, jax.devices()[0].device_kind, flush=True)

    def init(deck):
        s = logic._make_state(env.State, current_player=j.int8(0))
        return logic._init_for_next_round_from_prepared(
            s, assets(s, deck, env.game_config), env.game_config
        )

    def one(s, r, pos, ron, m, e, next_wall, last):
        # Choose independently from this engine's own prompt. No native trajectory input.
        seat = j.int32(s.current_player)
        at = s.round_state
        mask = s.legal_action_mask
        reaction = mask[84]
        confirm = mask[85] & (mask.sum() == 1)
        has = pos < m[19]
        code, actor, draw, tile = e.astype(j.int32)
        take_win = has & (code == 74) & mask[74] & ((actor & (1 << seat)) != 0)
        take_call = has & (code >= 75) & (code <= 83) & (actor == seat) & ~mask[74]
        skip = reaction & ~(take_win | take_call)
        action = j.where(confirm, 85, j.where(skip, 84, code))
        ron = j.where(take_win, ron | (1 << seat), ron)
        pos = pos + j.int32(~confirm & ~skip & (~take_win | (ron == actor)))
        own = ~reaction & ~confirm
        header = (
            (at.round != m[0])
            | (at.dealer != m[1])
            | (at.honba != m[2])
            | (at.kyotaku != m[3])
        )
        score = at.score * 100
        before = j.select(
            [
                (at.round_step == 0) & header,
                (at.round_step == 0) & (score != m[4:8]).any(),
                (take_win & (at.last_player != tile))
                | (take_call & (at.target != tile)),
                own & (~has | (actor != seat) | ((code >= 74) & (code <= 83))),
                own & (draw != 255) & (at.last_draw != draw),
                ~mask[action],
            ],
            [2, 3, 4, 5, 6, 7],
            default=0,
        )
        ns = env.step(s, action, next_wall)
        end = (ns.round_state.round_step == 0) | ns.terminated
        expected = m[8:12]
        expected = expected.at[j.argmax(expected)].add(
            j.where(last, 100000 - expected.sum(), 0)
        )
        diff = ns.round_state.score * 100 != expected
        at_diff = j.argmax(diff)
        after = j.select(
            [pos != m[19], ns.terminated != last, diff.any()], [8, 9, 10], default=0
        )
        failure = j.where(before != 0, before, j.where(end, after, 0))
        good = end & (failure == 0)
        packed = j.packbits(j.pad(mask, (0, 9)), bitorder="little")
        words = jax.lax.bitcast_convert_type(packed.reshape(3, 4), j.uint32)
        crc = j.where(r[2] == 0, j.uint32(2166136261), j.uint32(r[6]))
        for x in (*words, j.uint32(128 * seat + action)):
            crc = (crc ^ x) * j.uint32(16777619)
        observed = j.where(failure == 10, ns.round_state.score[at_diff] * 100, seat)
        wanted = j.where(failure == 10, expected[at_diff], action)
        report = j.array(
            [
                failure,
                r[1] + good,
                r[2] + (before == 0),
                r[3] + skip,
                j.where(failure, observed, 0),
                j.where(failure, wanted, 0),
                j.where(before == 0, j.int32(crc), r[6]),
                r[7] + confirm,
            ],
            dtype=j.int32,
        )
        trace = j.concatenate((words, j.array([128 * seat + action], dtype=j.uint32)))
        return ns, report, j.where(end, 0, pos), j.where(end, 0, ron), trace

    @jax.jit
    def run(starts, stops, decks, meta, tape, reference):
        def active(r):
            return (r[:, 0] == 0) & (starts + r[:, 1] < stops)

        def more(c):
            return j.any(active(c[1])) & (c[4] < 4096)

        def advance(c):
            s, r, pos, ron, step = c
            h = j.minimum(starts + r[:, 1], stops - 1)
            m = meta[h]
            event = tape[m[:, 18] + j.minimum(pos, m[:, 19] - 1)]
            next_wall = decks[j.minimum(h + 1, stops - 1)]
            new, report, pos, ron, trace = jax.vmap(one)(
                s, r, pos, ron, m, event, next_wall, h + 1 == stops
            )
            if reference is not None:
                lo, hi, expected = reference
                cursor = lo + r[:, 2]
                mismatch = (cursor >= hi) | j.any(
                    trace != expected[cursor].astype(j.uint32), axis=1
                )
                mismatch |= (starts + report[:, 1] == stops) & (cursor + 1 != hi)
                report = report.at[:, 0].set(j.where(mismatch, 12, report[:, 0]))
            return new, j.where(active(r)[:, None], report, r), pos, ron, step + 1

        s = jax.vmap(init)(decks[starts])
        zeros = j.zeros_like(starts)
        c = (s, j.zeros((len(starts), 8), j.int32), zeros, zeros, j.int32(0))
        r = jax.lax.while_loop(more, advance, c)[1]
        return r.at[:, 0].set(j.where(active(r), 1, r[:, 0]))

    def play(arrays, reference=None):
        offsets, decks, meta, tape = arrays
        # Group similar lengths to limit masked work, then restore original order.
        counts = np.add.reduceat(meta[:, 19], offsets[:-1])
        order = np.argsort(counts)
        size = min(16384, len(order))
        out = np.zeros((len(order), 8), np.int32)
        with patch.object(logic, "_prepare_next_round_assets", assets):
            walls, hands, actions = jax.device_put((decks, meta, tape))
            if reference is not None:
                spans, expected = reference
                expected = jax.device_put(expected)
            for i in range(0, len(order), size):
                ix = order[i : i + size]
                pad = np.pad(ix, (0, size - len(ix)), mode="edge")
                check = (
                    None
                    if reference is None
                    else (spans[pad], spans[pad + 1], expected)
                )
                ans = run(offsets[pad], offsets[pad + 1], walls, hands, actions, check)
                out[ix] = np.asarray(ans)[: len(ix)]
                print(i + len(ix), np.bincount(out[ix, 0]).tolist(), flush=True)
        return out

    return play
