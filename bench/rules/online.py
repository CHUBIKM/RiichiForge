"""Four backends, same on-policy PPO update. Reinitialize before each measurement.

The initial FP32 weights are exact multiples of powers of two. A shared Gumbel
tape makes the *online* action draw reproducible without supplying any actions.
The two optimizers have independent numerical implementations. Only their
initial inputs and collected discrete trajectories are expected to be exact.
"""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import optax
from ppo import JaxGames, CudaGames, learn, torch, nn
import mahjax

jax.config.update("jax_default_matmul_precision", "highest")
MB = 8192


class Hybrid:
    def __init__(self, n, workers, lib):
        self.workers = workers
        self.lib = ct.CDLL(str(lib.resolve()))
        self.lib.create_batch.argtypes = [ct.c_int]
        self.lib.create_batch.restype = ct.c_void_p
        self.lib.destroy_batch.argtypes = [ct.c_void_p]
        self.lib.destroy_batch.restype = None
        self.lib.advance_batch.argtypes = [ct.c_void_p, ct.c_int, ct.c_uint] + [ct.c_void_p] * 4
        self.lib.advance_batch.restype = ct.c_int
        self.batch = self.lib.create_batch(n)
        self.buf = np.empty((n, 130), np.int32)

    def close(self):
        self.lib.destroy_batch(self.batch)

    def poll(self, a):
        if a is not None:
            host = a.int().contiguous().cpu().numpy()
        rc = self.lib.advance_batch(
            self.batch,
            self.workers,
            self.seed,
            self.dealer.ctypes.data,
            self.walls.ctypes.data,
            None if a is None else host.ctypes.data,
            self.buf.ctypes.data,
        )
        if rc:
            raise RuntimeError("illegal CPU action")
        return torch.from_numpy(self.buf).cuda()


def model(seed):
    actor = nn.Sequential(
        nn.Linear(124, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 88)
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in (actor[0], actor[2], actor[4]):
            layer.weight.copy_(torch.randint(-1, 2, layer.weight.shape, generator=gen) / 8.0)
            layer.bias.zero_()
    return actor.cuda()


def forward(params, h):
    for i, (w, b) in enumerate(params):
        h = h @ w.T + b
        if i < 2:
            h = jax.nn.relu(h)
    return h


def scan_rollout(games, apply_fn=forward, *, report_hands=False):
    @jax.jit
    def collect(s, keys, x, params, noise):
        def tick(c, g):
            state, obs, i, err = c
            done = obs[:, 125] != 0
            h = obs[:, :124].astype(j.float32)
            y = apply_fn(params, h)
            z = j.where(h[:, 37:] > 0, y[:, :87], -j.inf)
            action = j.argmax(z + g, axis=1).astype(j.int32)
            lp = jax.nn.log_softmax(z)[j.arange(len(h)), action]
            new, i, nx, bad = games.step(state, action, keys, i)
            r = j.concatenate((h, obs[:, 124:125], action[:, None], lp[:, None], y[:, 87:88]), 1)
            row = j.where(done[:, None], 0.0, r)
            if report_hands:
                end = ~done & ((new.round_state.round_step == 0) | new.terminated)
                win = end & ((action==73) | (action==74) |
                             ((action==84) & state.pending_winners.any(axis=1)))
                row = (row, end.sum(), win.sum())
            return (new, nx, i, err | bad), row

        (_, x, _, err), buf = jax.lax.scan(
            tick, (s, x, j.zeros(len(x), j.int32), j.zeros(len(x), bool)), noise
        )
        ok = j.all((x[:, 125] != 0) & ~err)
        if report_hands:
            rows, ended, won = buf
            return rows, x[:,126:], ok, ended.sum(), won.sum()
        return buf, x[:, 126:], ok

    return collect


@torch.no_grad()
def collect_torch(game, x, net, noise, pilot=False):
    n = x.shape[0]
    ix = torch.arange(n, device="cuda")
    buf = torch.empty((len(noise), n, 128), device="cuda")
    for t in range(len(noise)):
        valid = x[:, 125] == 0
        h = x[:, :124].float()
        h[:, 37] += ~valid
        y = net(h)
        z = y[:, :87].masked_fill(h[:, 37:] == 0, -torch.inf)
        a = (z + noise[t]).argmax(1)
        lp = z.log_softmax(1)[ix, a]
        buf[t] = torch.cat((h, x[:, 124:125], a[:, None], lp[:, None], y[:, 87:88]), 1)
        buf[t].masked_fill_(~valid[:, None], 0.0)
        x = game.poll(a)
        if pilot and t % 32 == 31 and x[:, 125].all().item():
            break
    return buf[: t + 1], x[:, 126:], (x[:, 125] != 0).all() & ~game.errors.any()


def jax_learner(apply_fn=forward, *, chunk_verify=False, continuous=False, lr=3e-4, anchor=None, anchor_coef=0.):
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))

    def loss(params, mb, adv, target, keep):
        y = apply_fn(params, mb[:, :124])
        legal = mb[:, 37:124] > 0
        logp = jax.nn.log_softmax(j.where(legal, y[:, :87], -j.inf))
        lp = logp[j.arange(len(mb)), mb[:, 125].astype(j.int32)]
        ratio = j.exp(lp - mb[:, 126])
        gain = j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv)
        ent = -(j.exp(logp) * j.where(legal, logp, 0.0)).sum(1)
        v = y[:, 87]
        clip = mb[:, 127] + j.clip(v - mb[:, 127], -0.2, 0.2)
        per = -gain + 0.25 * j.maximum((v - target) ** 2, (clip - target) ** 2) - 0.01 * ent
        if anchor_coef:
            z = apply_fn(anchor, mb[:, :124])[:, :87]
            ref = jax.nn.log_softmax(j.where(legal, z, -j.inf))
            delta = j.where(legal, logp, 0.) - j.where(legal, ref, 0.)
            per = per + anchor_coef * (j.exp(logp)*delta).sum(1)
        return j.where(keep, per, 0.0).sum() / keep.sum()

    @jax.jit
    def update(params, state, buf, pay, dealer, perms):
        t, n, _ = buf.shape
        order = (j.arange(4) - dealer[:, None]) % 4
        ranks = j.argsort(j.argsort(order - pay * 4, axis=1), axis=1)

        def gae(c, row):
            next_v, tail, seen = c
            live = row[:, 37:124].sum(1) > 0
            idx = j.arange(n), row[:, 124].astype(j.int32)
            reward = j.where(seen[idx], 0.0, (3 - 2 * ranks[idx]) / 3.0)
            a = reward + next_v[idx] - row[:, 127] + 0.95 * tail[idx]
            return (
                next_v.at[idx].set(j.where(live, row[:, 127], next_v[idx])),
                tail.at[idx].set(j.where(live, a, tail[idx])),
                seen.at[idx].set(live | seen[idx]),
            ), a

        zeros = j.zeros((n, 4), j.float32)
        _, adv = jax.lax.scan(gae, (zeros, zeros, j.zeros((n, 4), bool)), buf, reverse=True)
        valid = buf[:, :, 37:124].sum(2).reshape(-1) > 0
        indices = j.nonzero(valid, size=perms.shape[1])[0]
        b = buf.reshape(-1, 128)[indices]
        a = adv.reshape(-1)[indices]
        target = a + b[:, 127]
        if continuous:
            # Statically padded permutation buffers avoid recompilation when the
            # number of active prompts changes. Exclude every padded row.
            count = valid.sum()
            active = j.arange(len(a)) < count
            mean = j.where(active, a, 0.).sum() / count
            centered = j.where(active, a - mean, 0.)
            a = centered / j.maximum(j.sqrt((centered * centered).sum() / count), 1e-8)
        else:
            count = len(b)
            a = (a - a.mean()) / j.maximum(a.std(), 1e-8)
        def check(rows):
            y = apply_fn(params, rows[:, :124])
            lp = jax.nn.log_softmax(j.where(rows[:, 37:124] > 0, y[:, :87], -j.inf))
            return j.abs(lp[j.arange(len(rows)), rows[:,125].astype(j.int32)] - rows[:,126]).max()

        if chunk_verify:
            # Keep large convolution/attention activations bounded, like CUDA.
            # The final block repeats the last real row instead of introducing an empty mask.
            def verify_block(i, worst):
                ix = j.minimum(i * MB + j.arange(MB), count-1)
                return j.maximum(worst, check(b[ix]))
            drift = jax.lax.fori_loop(0,(count+MB-1)//MB,verify_block,j.float32(0))
        else:
            drift = check(b)

        def batch(c, ids):
            params, state = c
            keep = ids >= 0
            ids = j.maximum(0, ids)
            value, grad = jax.value_and_grad(loss)(params, b[ids], a[ids], target[ids], keep)
            updates, state = tx.update(grad, state, params)
            return (optax.apply_updates(params, updates), state), value

        ids = j.pad(perms, ((0, 0), (0, (-len(b)) % MB)), constant_values=-1).reshape(-1, MB)
        if continuous:
            def guarded(c, order):
                return jax.lax.cond(order[0] >= 0, lambda x: batch(x, order),
                                    lambda x: (x, j.float32(0)), c)

            (new, state), ls = jax.lax.scan(guarded, (params, state), ids)
            return new, state, ls, drift, count
        (new, _), ls = jax.lax.scan(batch, (params, state), ids)
        return new, ls, drift, valid.sum()

    return tx.init, update


def array(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=68101)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--lib", type=Path, default=Path("xgpu/hybrid.so"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert jax.default_backend() == "gpu" and mahjax.__version__ == "0.3.4"
    n = args.batch
    assert 0 < n <= 4096 and args.repeat > 0
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    jg = JaxGames()
    cg = CudaGames(n)
    cpu = Hybrid(n, args.workers, args.lib)
    cpu.seed = args.seed
    cpu.errors = torch.zeros(n, device="cuda", dtype=torch.bool)
    start = time.perf_counter()
    a = jg.start(args.seed, n)
    b = cg.start(args.seed, jg)
    cpu.walls = cg.walls.cpu().numpy()
    cpu.dealer = cg.dealer.cpu().numpy()
    assert torch.equal(a, b) and torch.equal(a, cpu.poll(None))
    init_s, init_x = jg.s, jax.device_put(a.cpu().numpy())
    init_counter = jg.counter
    net = model(args.seed)
    params = tuple(
        (j.asarray(array(net[i].weight)), j.asarray(array(net[i].bias))) for i in [0, 2, 4]
    )
    collect = scan_rollout(jg)
    init, update = jax_learner()
    init_state = init(params)
    dealer = j.asarray(cpu.dealer)
    gumbel = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    pilot, pay, ok = collect_torch(cg, b, net, gumbel, True)
    assert ok.item()
    ticks = len(pilot)
    count = int((pilot[:, :, 37:124].sum(2) > 0).sum().item())
    hist = cg.e.stats()[:, 18:28].sum(0).tolist()
    print("pilot", count, ticks, hist, flush=True)
    del pilot
    noise = gumbel[:ticks]
    jnoise = jax.dlpack.from_dlpack(noise)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    perms = j.stack(
        [
            jax.dlpack.from_dlpack(torch.randperm(count, device="cuda", generator=rng).int())
            for _ in range(2)
        ]
    )
    result = dict(
        batch=n,
        seed=args.seed,
        workers=args.workers,
        steps=count,
        ticks=ticks,
        reasons=hist,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        jax=jax.__version__,
        mahjax=mahjax.__version__,
        init_s=time.perf_counter() - start,
        rollouts={},
    )
    names = ["cuda_torch", "mahjax_torch", "mahjax_jax", "cpu_torch"]
    reference = None
    for it in range(args.repeat + 1):
        shift = (it + args.seed) % len(names)
        for name in names[shift:] + names[:shift]:
            if name == "mahjax_jax":
                jax.block_until_ready((init_s, init_x, params, jnoise, init_state, perms, dealer))
            else:
                if name == "cuda_torch":
                    env = cg
                    cg.e.reset(
                        args.seed, policy=False, deck=cg.walls[:, 0].contiguous(), dealer=cg.dealer
                    )
                    cg.errors.zero_()
                    x = cg.view()
                elif name == "cpu_torch":
                    env = cpu
                    x = cpu.poll(None)
                else:
                    env = jg
                    jg.s = init_s
                    jg.counter = init_counter
                    jg.errors.zero_()
                    x = a
                net = model(args.seed)
                opt = torch.optim.Adam(net.parameters(), lr=3e-4, fused=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            if name == "mahjax_jax":
                buf, pay, ok = jax.block_until_ready(
                    collect(init_s, jg.keys, init_x, params, jnoise)
                )
            else:
                buf, pay, ok = collect_torch(env, x, net, noise)
                torch.cuda.synchronize()
            mid = time.perf_counter()
            if name == "mahjax_jax":
                new, ls, drift, size = jax.block_until_ready(
                    update(params, init_state, buf, pay, dealer, perms)
                )
            else:
                times, lanes = torch.where(buf[:, :, 37:124].sum(2) > 0)
                flat = buf[times, lanes]
                ls, drift = learn(net, opt, flat, lanes, pay, cg.e, cg.dealer, args.seed)
                torch.cuda.synchronize()
                size = len(flat)
                new = [(net[i].weight, net[i].bias) for i in [0, 2, 4]]
            end = time.perf_counter()
            assert bool(ok) and int(size) == count and float(drift) < 1.0e-4
            losses = array(ls)
            weights = np.concatenate([array(x).ravel() for layer in new for x in layer])
            assert np.isfinite(weights).all() and np.isfinite(losses).all()
            # Only the semantic columns, excluding FP32 log-prob and value, enter this hash.
            # Hash per time block to bound host memory.
            trace = hashlib.sha256()
            for i in range(0, ticks, 64):
                trace.update(array(buf[i : i + 64, :, :126]).astype(np.int8).tobytes())
            hashes = (trace.hexdigest(), sha(array(pay)))
            if reference is None:
                reference = (hashes, weights, losses)
            diff = float(np.max(np.abs(reference[1] - weights)))
            first = float(abs(reference[2][0] - losses[0]))
            rec = dict(
                collect_s=mid - t,
                learn_s=end - mid,
                trace=hashes[0],
                pay=hashes[1],
                optimizer_steps=len(losses),
                logp_error=float(drift),
                weight_max_error=diff,
                first_loss_error=first,
                post=sha(weights),
            )
            result["rollouts"].setdefault(name, []).append(rec)
            print(
                it,
                name,
                "seconds",
                round(mid - t, 4),
                round(end - mid, 4),
                "delta",
                diff,
                first,
                hashes[0][:10],
                flush=True,
            )
            args.out.write_text(json.dumps(result, indent=2))
            assert reference[0] == hashes, "discrete trajectory mismatch"
            assert len(losses) == len(reference[2]) and first < 1.0e-4
            if name != "mahjax_jax" and names[args.seed % 4] != "mahjax_jax":
                assert rec["post"] == sha(reference[1])
            if name != "mahjax_jax":
                del flat, net, opt
            del buf, ls, new
    result["complete"] = True
    args.out.write_text(json.dumps(result, indent=2))
    cg.e.close()
    cpu.close()


if __name__ == "__main__":
    main()
