"""Complete MahJax games, with bounded storage and early exit at 32-tick boundaries."""

import jax
import jax.numpy as j


def rollout(games, forward):
    @jax.jit
    def collect(s, keys, x, params, noise):
        horizon, n, _ = noise.shape
        assert horizon % 32 == 0

        def tick(c, g):
            state, obs, i, err = c
            done = obs[:, 125] != 0
            h = obs[:, :124].astype(j.float32)
            y = forward(params, h)
            z = j.where(h[:, 37:] > 0, y[:, :87], -j.inf)
            action = j.argmax(z + g, axis=1).astype(j.int32)
            lp = jax.nn.log_softmax(z)[j.arange(n), action]
            new, next_i, nx, bad = games.step(state, action, keys, i)
            r = j.concatenate(
                (h, obs[:, 124:125], action[:, None], lp[:, None], y[:, 87:88]), 1
            )
            end = ~done & ((new.round_state.round_step == 0) | new.terminated)
            win = end & (
                (action == 73)
                | (action == 74)
                | ((action == 84) & state.pending_winners.any(axis=1))
            )
            return (new, nx, next_i, err | (bad & ~done)), (
                j.where(done[:, None], 0.0, r),
                i,
                end.sum(),
                win.sum(),
            )

        def more(c):
            return (c[0] < horizon) & j.any(c[1][1][:, 125] == 0)

        def block(c):
            pos, carry, buf, ords, hands, wins = c
            carry, (rows, indices, h, w) = jax.lax.scan(
                tick, carry, jax.lax.dynamic_slice_in_dim(noise, pos, 32)
            )
            buf = jax.lax.dynamic_update_slice_in_dim(buf, rows, pos, axis=0)
            ords = jax.lax.dynamic_update_slice_in_dim(ords, indices, pos, axis=0)
            return pos + 32, carry, buf, ords, hands + h.sum(), wins + w.sum()

        start = (s, x, j.zeros(n, j.int32), j.zeros(n, bool))
        ticks, (_, obs, _, err), buf, ords, hands, wins = jax.lax.while_loop(
            more,
            block,
            (
                j.int32(0),
                start,
                j.zeros((horizon, n, 128), j.float32),
                j.zeros((horizon, n), j.int32),
                j.int32(0),
                j.int32(0),
            ),
        )
        ok = j.all((obs[:, 125] != 0) & ~err)
        return buf, obs[:, 126:], ok, ords, hands, wins, ticks

    return collect
