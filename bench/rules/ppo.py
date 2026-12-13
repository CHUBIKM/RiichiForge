"""Paired full hanchans with all prompts and the same 87-way PyTorch policy."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as j
import mahjax
from mahjax.common.tile import Tile

if os.environ.get("CUDA_PACKAGES"):
    sys.path.append(os.environ["CUDA_PACKAGES"])
import torch
from torch import nn

from mahjong.rl.cuda_arena import CudaArena
from mahjong.rl.device_ppo import seat_targets


class JaxGames:
    def __init__(self):
        env = mahjax.make("red_4p", round_mode="half", round_end="auto", observe_type="dict")
        self.init = jax.jit(jax.vmap(env.init))

        def view(s):
            return j.concatenate(
                [
                    s.players.hand_with_red[s.current_player],
                    s.legal_action_mask,
                    j.stack((s.current_player, s.terminated)),
                    s.round_state.score * 100,
                ]
            ).astype(j.int32)

        def step(s, a, keys, i):
            illegal = ~s.legal_action_mask[a]
            new = env.step(s, a, keys[i])
            i = i + ((new.round_state.round_step == 0) & ~new.terminated)
            return new, i, view(new), illegal | (i >= keys.shape[0])

        self.step = jax.jit(jax.vmap(step))
        self.view = jax.jit(jax.vmap(view))
        self.decks = jax.jit(
            lambda keys, tiles: jax.vmap(
                jax.vmap(
                    lambda k: Tile.from_tile_id_to_tile(jax.random.permutation(k, tiles)).astype(
                        j.int8
                    )
                )
            )(keys)
        )

    def start(self, seed, n):
        self.keys = jax.random.split(jax.random.PRNGKey(seed + 100000), (n, 63))
        self.s = self.init(jax.random.split(jax.random.PRNGKey(seed), n))
        self.counter = j.zeros(n, j.int32)
        self.errors = torch.zeros(n, device="cuda", dtype=torch.bool)
        return torch.from_dlpack(self.view(self.s))

    def poll(self, a):
        self.s, self.counter, x, err = self.step(
            self.s, jax.dlpack.from_dlpack(a.int()), self.keys, self.counter
        )
        self.errors.logical_or_(torch.from_dlpack(err))
        return torch.from_dlpack(x)


class CudaGames:
    def __init__(self, n):
        self.e = CudaArena(n, rules="mahjax_red_4p")
        self.red = torch.tensor([4, 13, 22], device="cuda")
        self.ids = torch.arange(87, device="cuda")

    def start(self, seed, jax_env):
        s = jax_env.s.round_state
        deck = torch.from_dlpack(s.deck).contiguous()
        dealer = torch.from_dlpack(s.dealer).int().contiguous()
        # CUDA still executes the regular shuffle at every hand transition.
        # Replace the generated wall with the one determined by the JAX hand key.
        self.walls = torch.cat(
            (
                deck[:, None, :],
                torch.from_dlpack(jax_env.decks(jax_env.keys, jax_env.s.constants.TILE_IDS)),
            ),
            1,
        ).contiguous()
        assert self.walls.shape == (self.e.n, 64, 136) and self.walls.dtype == torch.int8
        self.e.reset(seed, policy=False, deck=deck, dealer=dealer)
        self.errors = torch.zeros(self.e.n, device="cuda", dtype=torch.bool)
        self.dealer = dealer
        return self.view()

    def view(self):
        f = self.e.frames
        stats = self.e.stats()
        self.errors.logical_or_(stats[:, 0] != 0)
        h = f[:, :34] & 7
        red = (f.index_select(1, self.red) >> 24) & 7
        h[:, self.red] -= red
        mask = (f[:, 91 + (self.ids >> 5)] >> (self.ids % 32)) & 1
        return torch.cat((h, red, mask, f[:, 89:90], stats[:, 1:2], stats[:, 6:10]), 1).int()

    def poll(self, a):
        e = self.e
        e._launch("step_ids", e.state, e.frames, a, e.n, 0, self.walls, 64)
        return self.view()


def predict(net, x):
    y = net(x)
    return y[:, :87].masked_fill(x[:, 37:124] == 0, -torch.inf).log_softmax(1), y[:, 87]


@torch.no_grad()
def play(env, x, net, u):
    n = x.shape[0]
    ix = torch.arange(n, device="cuda")
    buf = torch.empty((len(u), n, 128), device="cuda")
    for t in range(len(u)):
        valid = x[:, 125] == 0
        # Finished rows are inert and get removed before GAE and optimization.
        h = x[:, :124].float()
        h[:, 37] += ~valid
        lp, value = predict(net, h)
        allowed = h[:, 37:124] > 0
        cdf = lp.exp().cumsum(1)
        a = ((cdf >= u[t, :, None]) & allowed).int().argmax(1)
        a = torch.where(allowed[ix, a], a, allowed.int().argmax(1))
        buf[t] = torch.cat((h, x[:, 124:125], a[:, None], lp[ix, a, None], value[:, None]), 1)
        buf[t, :, 124].masked_fill_(~valid, -1)
        x = env.poll(a)
        if t % 32 == 31 and x[:, 125].all().item():
            break
    valid = buf[: t + 1, :, 124] >= 0
    time_ix, lane = torch.where(valid)
    b = buf[time_ix, lane]
    ok = (x[:, 125].bool() & ~env.errors & (x[:, 126:].sum(1) == 100000)).all()
    return b, lane, x[:, 126:], ok, t + 1


def learn(net, opt, b, lane, pay, arena, dealer, seed, *, permutations=None, mark=None):
    # Rank ties in starting seat order, then use the same per-seat GAE on both paths.
    seat = (torch.arange(4, device="cuda") - dealer[:, None]) % 4
    ranks = (-(pay * 4 - seat)).argsort(1).argsort(1)
    stats = torch.zeros((arena.n, 14), dtype=torch.int32, device="cuda")
    stats[:, 10:14] = ranks
    frames = torch.empty((len(b), 90), dtype=torch.int32, device="cuda")
    frames[:, 88] = lane
    frames[:, 89] = b[:, 124]
    adv, target, _, _ = seat_targets(arena, frames, b[:, 127].contiguous(), stats, 0, 1.0, 0.95)
    adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)
    if mark is not None:
        mark()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        lp, _ = predict(net, b[:, :124])
        drift = (lp.gather(1, b[:, 125:126].long()).flatten() - b[:, 126]).abs().max()
    if mark is not None:
        mark()
    losses = []
    for epoch in range(2):
        order = (torch.randperm(len(b), device="cuda", generator=rng)
                 if permutations is None else permutations[epoch])
        for ids in order.split(8192):
            m = b.index_select(0, ids)
            lp, v = predict(net, m[:, :124])
            ratio = (lp.gather(1, m[:, 125:126].long()).flatten() - m[:, 126]).exp()
            gain = torch.minimum(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids])
            ent = -(lp.exp() * lp.masked_fill(m[:, 37:124] == 0, 0)).sum(1)
            clip = m[:, 127] + (v - m[:, 127]).clamp(-0.2, 0.2)
            loss = (
                -gain
                + 0.25 * torch.maximum((v - target[ids]).square(), (clip - target[ids]).square())
                - 0.01 * ent
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            losses.append(loss.detach())
    return torch.stack(losses), drift


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=8028)
    p.add_argument("--updates", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert jax.default_backend() == "gpu" and mahjax.__version__ == "0.3.4" and args.updates >= 2
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    n = args.batch
    jg = JaxGames()
    cg = CudaGames(n)
    model = nn.Sequential(
        nn.Linear(124, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 88)
    ).cuda()
    cohort = [("jax", jg, deepcopy(model)), ("cuda", cg, deepcopy(model))]
    opts = {
        name: torch.optim.Adam(net.parameters(), lr=3e-4, fused=True) for name, _, net in cohort
    }
    report = dict(
        batch=n,
        seed=args.seed,
        weights=sum(p.numel() for p in model.parameters()),
        device=torch.cuda.get_device_name(),
        updates=[],
    )
    for i in range(args.updates):
        seed = args.seed + i
        a = jg.start(seed, n)
        b = cg.start(seed, jg)
        assert torch.equal(a, b)
        u = torch.rand(2048, n, device="cuda")
        row = {}
        traces = {}
        for name, env, net in cohort[:: 1 if i % 2 == 0 else -1]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            buf, lane, pay, ok, ticks = play(env, a if name == "jax" else b, net, u)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            losses, err = learn(net, opts[name], buf, lane, pay, cg.e, cg.dealer, seed)
            torch.cuda.synchronize()
            end = time.perf_counter()
            assert ok.item() and torch.isfinite(losses).all() and err.item() < 1e-4, (name, ok, err)
            row[name] = dict(
                n=len(buf),
                ticks=ticks,
                collect_s=mid - t,
                learn_s=end - mid,
                trace=digest(buf),
                lanes=digest(lane),
                pay=digest(pay),
                optimizer_steps=len(losses),
                logp_error=err.item(),
                post=digest(torch.cat([p.flatten() for p in net.parameters()])),
            )
            print(i, name, row[name], flush=True)
            traces[name] = (buf, lane)
            del buf
        report["updates"].append(row)
        args.out.write_text(json.dumps(report, indent=2))
        if row["jax"]["trace"] != row["cuda"]["trace"]:
            # Outside timing. Find the first differing pre-action state and
            # keep its exact wall, both histories and masks for reproduction.
            import numpy as np

            states = []
            for name in ("jax", "cuda"):
                buf, lane = traces[name]
                dense = torch.zeros((len(u), n, 126), device="cuda", dtype=torch.int8)
                lengths = torch.bincount(lane, minlength=n)
                dense[torch.arange(len(u), device="cuda")[:, None] < lengths] = buf[:, :126].to(
                    torch.int8
                )
                states.append(dense)
            times, lanes = torch.where((states[0] != states[1]).any(-1))
            if len(times):
                k, p = int(times[0]), int(lanes[0])
                print("Divergence at", i, k, p, "dealer", int(cg.dealer[p]))
                for state in states:
                    print(
                        state[k, p, :37].cpu().tolist(),
                        torch.where(state[k, p, 37:124])[0].cpu().tolist(),
                        state[k, p, 124:].cpu().tolist(),
                    )
                    print("history", state[max(0, k - 15) : k, p, 124:].cpu().tolist())
                np.savez_compressed(
                    args.out.with_suffix(".case.npz"),
                    jax=states[0][:, p].cpu().numpy(),
                    cuda=states[1][:, p].cpu().numpy(),
                    deck=cg.walls[p].cpu().numpy(),
                    dealer=int(cg.dealer[p]),
                )
        del traces
        for key in ("n", "trace", "lanes", "pay", "post"):
            assert row["jax"][key] == row["cuda"][key], key
    for name in opts:
        rows = [u[name] for u in report["updates"][1:]]
        total = sum(r["n"] for r in rows)
        collect = sum(r["collect_s"] for r in rows)
        learn_s = sum(r["learn_s"] for r in rows)
        report[name] = dict(
            decisions=total, rollout_dps=total / collect, dps=total / (collect + learn_s)
        )
        print(name, report[name])
    args.out.write_text(json.dumps(report, indent=2))
    cg.e.close()


if __name__ == "__main__":
    main()
