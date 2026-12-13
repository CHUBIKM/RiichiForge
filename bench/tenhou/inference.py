"""Score held-out actions at actual Tenhou states. No PPO updates or simulated policy actions."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax
import jax.numpy as j
from mahjax.common import logic
import mahjax
import numpy as np

from ppo import CudaGames, JaxGames, torch
from online import forward, array, sha
from policy import from_bc, weights
from native_update import params_of
from train_pair import settings
from upstream import assets


def standalone(net, params, obs, n, apply_fn=forward):
    # Rotate the same 256 batches through PyTorch and JAX. Both return 88 raw outputs.
    trials = 256
    take = np.random.default_rng(47291).choice(len(obs), size=trials * n, replace=False)
    data = np.ascontiguousarray(obs[take])
    h = torch.as_tensor(data, device="cuda", dtype=torch.float32)
    torch_batches = list(h.split(n))
    jax_batches = [jax.dlpack.from_dlpack(x) for x in torch_batches]
    apply = jax.jit(apply_fn)
    stats = dict(input_sha256=sha(data), calls=trials)
    refs = []
    with torch.no_grad():
        for name, batches in (("torch", torch_batches), ("jax", jax_batches)):
            call = (
                (lambda x: net(x)) if name == "torch" else (lambda x: apply(params, x))
            )

            def wait(output):
                if name == "jax":
                    jax.block_until_ready(output)
                else:
                    torch.cuda.synchronize()

            wait([call(x) for x in batches[:16]])
            durations = []
            for x in batches:
                start = time.perf_counter()
                wait(call(x))
                durations.append(time.perf_counter() - start)
            runs = []
            for _ in range(5):
                torch.cuda.synchronize()
                start = time.perf_counter()
                results = [call(x) for x in batches]
                wait(results)
                runs.append(time.perf_counter() - start)
                if not refs:
                    refs = [array(y) for y in results]
                del results
            stats[name] = dict(seconds=runs, latency_s=durations)
        # Validate every raw logit and value outside the timed section.
        max_error = 0.0
        for x, ref in zip(jax_batches, refs):
            candidate = array(apply(params, x))
            assert np.isfinite(candidate).all()
            max_error = max(max_error, float(np.abs(ref - candidate).max()))
        assert max_error < 1e-4, max_error
        stats["max_error"] = max_error
    return stats


def score_jax(games, apply_fn=forward):
    @jax.jit
    def run(state, x, walls, moves, limit, params):
        n = len(x)

        def advance(c):
            state, x, idx, t, count, lp, value, err = c
            live = x[:, 125] == 0
            h = x[:, :124].astype(j.float32)
            y = apply_fn(params, h)
            action = moves[t]
            logits = j.where(h[:, 37:] > 0, y[:, :87], -j.inf)
            logp = jax.nn.log_softmax(logits)[j.arange(n), action]
            new, idx, nx, bad = games.step(state, action, walls, idx)
            return (
                new,
                nx,
                idx,
                t + 1,
                count + live,
                lp + j.where(live, logp, 0.0),
                value + j.where(live, y[:, 87], 0.0),
                err | bad,
            )

        iz = j.zeros(n, j.int32)
        z = j.zeros(n, j.float32)
        _, x, idx, _, count, lp, value, err = jax.lax.while_loop(
            lambda c: c[3] < limit,
            advance,
            (state, x, iz, j.int32(0), iz, z, z, j.zeros(n, bool)),
        )
        return count, idx + 1, x[:, 126:], lp, value, j.all((x[:, 125] != 0) & ~err)

    return run


@torch.no_grad()
def score_torch(game, x, actions, limit, net):
    n = len(x)
    lp = torch.zeros(n, device="cuda")
    value = torch.zeros_like(lp)
    count = torch.zeros(n, dtype=torch.int32, device="cuda")
    seats = torch.arange(n, device="cuda")
    for t in range(limit):
        live = x[:, 125] == 0
        h = x[:, :124].float()
        h[:, 37] += ~live
        y = net(h)
        logits = y[:, :87].masked_fill(h[:, 37:] == 0, -torch.inf)
        lp += torch.where(live, logits.log_softmax(1)[seats, actions[t]], 0.0)
        value += torch.where(live, y[:, 87], 0.0)
        count += live
        x = game.poll(actions[t])
    if isinstance(game, CudaGames):
        hands = game.e.stats()[:, 3]
    else:
        hands = torch.from_dlpack(game.counter) + 1
    return count, hands, x[:, 126:], lp, value, ((x[:, 125] != 0) & ~game.errors).all()


def run(folder, out, n, scale, *, policy=None):
    info = settings(n, scale)
    if policy is None:
        model = from_bc(folder, scale).eval()
        params = params_of(model)
        apply_fn = forward
        initial = weights(model)
        names = ["cuda", "mahjax_torch", "mahjax_jax"]
    else:
        model, params, apply_fn, initial, kind = policy
        info["kind"] = kind
        names = ["cuda", "mahjax_jax"]
    split = json.loads((folder / "split.json").read_text())
    start = split["train_rows"]
    obs = np.load(folder / "obs.npy", mmap_mode="r")[start:]
    labels = np.load(folder / "actions.npy")
    ix = np.load(folder / "index.npy")[split["train_games"] :]
    expected = np.load(folder / "expected.npy")[split["train_games"] :]
    assert (
        sha(obs) == split["heldout_obs"]
        and sha(labels[start:]) == split["test_actions"]
    )
    for key in ("index", "expected"):
        assert sha(np.load(folder / (key + ".npy"))) == split["source"][key]
    data = folder.parent / "data"
    decks, ends = [], []
    for p in sorted(data.glob("part-*.npz")):
        with np.load(p) as f:
            decks.append(f["decks"])
            ends.append(f["meta"][:, 12])
    decks, ends = map(np.concatenate, (decks, ends))
    assert sha(decks) == split["source"]["decks"]
    info.update(
        initial=initial,
        measurements=[],
        standalone=standalone(model, params, obs, n, apply_fn),
    )
    print("forward", n, info["standalone"]["max_error"], flush=True)
    cg, jg = CudaGames(n), JaxGames()
    cg.errors = torch.zeros(n, dtype=torch.bool, device="cuda")
    env = mahjax.make(
        "red_4p", round_mode="half", round_end="auto", observe_type="dict"
    )

    @jax.jit
    @jax.vmap
    def init(deck):
        s = logic._make_state(env.State, current_player=j.int8(0))
        return logic._init_for_next_round_from_prepared(
            s, assets(s, deck, env.game_config), env.game_config
        )

    compiled = score_jax(jg, apply_fn)
    order = np.random.default_rng(47292).permutation(len(ix))
    # Equal batches from the same holdout. Wrap only at the end of the permutation.
    z = j.zeros(n, j.int32)
    stride = max(n, 4096)
    groups = np.resize(order, stride * 5).reshape(5, stride)[:, :n]
    info["unique_games"] = len(np.unique(groups))
    for i in range(-1, 5):
        ids = groups[max(i, 0)]
        r = ix[ids]
        ref = expected[ids]
        steps = int(ref[:, 1].sum())
        hands = int(ref[:, 2].sum())
        limit = int(ref[:, 1].max())
        assert limit <= 2048 and ref[:, 2].max() <= 63
        wall_index = np.minimum(r[:, 0:1] + np.arange(64), r[:, 1:2] - 1)
        walls = decks[wall_index]
        wins = int(((ends[wall_index] < 3) & (np.arange(64) < ref[:, 2:3])).sum())
        assert ref[:, 0].sum() == 0
        ticks = np.arange(2048)[:, None]
        actions = labels[np.minimum(r[:, 2] + ticks, r[:, 3] - 1)]
        actions = np.where(ticks < ref[:, 1], actions, 0).astype(np.int32)
        action_t = torch.from_numpy(actions).cuda().long()
        action_j = j.asarray(actions)
        ws, keys = j.asarray(walls[:, 0]), j.asarray(walls[:, 1:])
        state = init(ws)
        x = jg.view(state)
        cg.walls = torch.from_numpy(walls).cuda()
        cg.dealer = torch.zeros(n, device="cuda", dtype=torch.int32)
        cg.e.reset(0, policy=False, deck=cg.walls[:, 0].contiguous(), dealer=cg.dealer)
        cg.errors.zero_()
        first = cg.view()
        assert torch.equal(first, torch.from_dlpack(x))
        jg.s, jg.keys, jg.counter = state, keys, z
        jg.errors = torch.zeros(n, dtype=torch.bool, device="cuda")
        row = dict(
            games=n,
            steps=steps,
            hands=hands,
            wins=wins,
            ticks=limit,
            input=sha(r),
            expected=sha(ref),
            action_tape=sha(actions),
        )
        score = None
        offset = (i + 1) % len(names)
        for name in names[offset:] + names[:offset]:
            jax.block_until_ready((x, keys, state, params, action_j))
            inp = first if name == "cuda" else torch.from_dlpack(x)
            torch.cuda.synchronize()
            with patch.object(logic, "_prepare_next_round_assets", assets):
                t = time.perf_counter()
                if name == "mahjax_jax":
                    result = jax.block_until_ready(
                        compiled(state, x, keys, action_j, j.int32(limit), params)
                    )
                else:
                    result = score_torch(
                        cg if name == "cuda" else jg, inp, action_t, limit, model
                    )
                    torch.cuda.synchronize()
                duration = time.perf_counter() - t
            count, nh, pay, lp, v, ok = map(array, result)
            assert bool(ok) and np.isfinite(lp).all() and np.isfinite(v).all()
            np.testing.assert_array_equal(np.column_stack((count, nh, pay)), ref[:, 1:])
            if score is None:
                score = (lp, v)
            diff = max(
                float(np.abs(lp - score[0]).max()), float(np.abs(v - score[1]).max())
            )
            assert diff < 0.01, (name, diff)
            row[name] = dict(
                seconds=duration,
                nll=-float(lp.astype(np.float64).sum()) / steps,
                score_error=diff,
                report=sha(np.column_stack((count, nh, pay))),
            )
            print(
                "replay",
                n,
                i,
                name,
                steps,
                wins,
                hands,
                round(duration, 4),
                diff,
                flush=True,
            )
        if i >= 0:
            info["measurements"].append(row)
            out.with_suffix(".tmp").write_text(json.dumps(info, indent=2) + "\n")
    out.with_suffix(".tmp").replace(out)
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("batch", type=int)
    p.add_argument("scale", type=int)
    a = p.parse_args()
    run(a.folder, a.out, a.batch, a.scale)
