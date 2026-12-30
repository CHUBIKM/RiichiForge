"""Two independent learners: a shared deal/noise schedule, never a shared optimizer."""

import argparse
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import jax

from compare import Captured, torch, make_pair
from control import cuda_model, perm
from online import collect_torch, jax_learner, sha
from ppo import CudaGames, JaxGames
from jax_rollout import rollout
from state import (
    load_pair,
    capture_cuda,
    capture_jax,
    restore_cuda,
    restore_jax,
    summarize,
    write,
)
from mahjong.rl.models.fast_inference import PackedPolicy
from mahjong.rl.mlp_ppo import GraphPPO, MB


class Tagged(CudaGames):
    def poll(self, a):
        self.index[self.tick].copy_(self.e.frames[:, 90])
        self.tick += 1
        return super().poll(a)


def validate(buf, ordinals, pay, hands, ids, count, model, params, apply):
    # Untimed validation of active IDs, exact distinct caller counts and a
    # deterministic policy-shift probe on actual on-policy decisions.
    n = buf.shape[1]
    ix = torch.where(buf[:, :, 37:124].sum(2).flatten() > 0)[0]
    assert len(ix) == count
    # Bound temporary memory for the untimed finite check on multi-GB rollouts.
    assert torch.stack([torch.isfinite(x).all() for x in buf.split(32)]).all()
    assert (pay.sum(1) == 100000).all()
    flat = buf.view(-1, 128)
    a = flat[ix, 125].long()
    assert (flat[ix, 37 + a] == 1).all()
    calls = (a >= 75) & (a <= 83)
    loc = ix[calls]
    key = (loc % n) * 64 + ordinals.flatten()[loc].long()
    seat = flat[loc, 124].long()
    assert (key >= 0).all() and (key < n * 64).all()
    opened = int(torch.count_nonzero(torch.bincount(key * 4 + seat, minlength=n * 256)))
    counts = torch.bincount(a, minlength=87).tolist()
    assert sum(counts) == count and 0 <= opened <= 4 * hands
    probe = flat[ix[ids[0, : min(32768, count)]]].contiguous()
    x = probe[:, :124].contiguous()
    if params is not None:
        logits = torch.from_dlpack(apply(params, jax.dlpack.from_dlpack(x)))
    else:
        with torch.no_grad():
            logits = model(x)
    lp = logits[:, :87].masked_fill(x[:, 37:] == 0, -torch.inf).log_softmax(1)
    selected = lp.gather(1, probe[:, 125:126].long()).flatten()
    ratio = selected - probe[:, 126]
    entropy = -(lp.exp() * lp.masked_fill(x[:, 37:] == 0, 0.0)).sum(1)
    metrics = dict(
        approx_kl=float((ratio.expm1() - ratio).mean()),
        clip_fraction=float((ratio.expm1().abs() > 0.2).float().mean()),
        entropy=float(entropy.mean()),
        value_rms=float(logits[:, 87].square().mean().sqrt()),
    )
    assert np.isfinite(list(metrics.values())).all()
    return dict(
        chi=sum(counts[78:84]),
        pon=sum(counts[75:77]),
        kan=counts[77],
        riichi=counts[72],
        open_seats=opened,
        probe=len(x),
        **metrics,
    )


def run(a):
    kind, n = a.kind, a.n
    resume = None
    if a.resume is not None:
        if a.record is None:
            raise ValueError("supply --record and --resume together")
        resume = json.loads(a.record.read_text())
        if (resume["kind"], resume["batch"], resume.get("lr", 3e-4)) != (kind, n, a.lr):
            raise ValueError("resume requires matching policy, batch and learning rate")
        if resume.get("anchor_coef", 0.0) != a.anchor_coef:
            raise ValueError("anchor coefficient changed")
        if a.index is None:
            a.index = resume["rounds"]
        if a.index not in (0, resume["rounds"] // 2, resume["rounds"]):
            raise ValueError("choose a retained checkpoint")
        a.seed = resume["history"][a.index]["seed"] + 1
    cap = ((n * 1024 + MB - 1) // MB) * MB
    horizon = 2048
    prefix = f"{kind}-{n}-{a.seed}"
    folder = a.checkpoints / prefix
    folder.mkdir(exist_ok=False, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / (prefix + ".json")
    info, net, params, fn = make_pair(a.root / kind, kind, n)
    cg, jg = Tagged(n), JaxGames()
    learner = GraphPPO(
        cuda_model(net, True), cap, streaming=True, lr=a.lr, anchor_coef=a.anchor_coef
    )
    frozen = PackedPolicy(net) if kind == "resnet" else None
    policy = Captured(frozen or learner.model, n)
    init, update = jax_learner(
        fn,
        chunk_verify=True,
        continuous=True,
        lr=a.lr,
        anchor=params,
        anchor_coef=a.anchor_coef,
    )
    adam = init(params)
    collect = rollout(jg, fn)
    apply = jax.jit(fn)
    initial = {"cuda": capture_cuda(learner), "jax": capture_jax(params, adam)}
    assert summarize(initial["cuda"]) == summarize(initial["jax"])
    if resume is not None:
        if info["source"] != resume["source"] or info["initial"] != resume["initial"]:
            raise ValueError("model or demonstration mismatch")
        initial = load_pair(a.resume, a.index, resume, initial["cuda"])
        restore_cuda(learner, initial["cuda"])
        params, adam = restore_jax(params, adam, initial["jax"])
        info["resumed"] = dict(index=a.index, seed=resume["seed"], job=resume["job"])
    info.update(
        seed=a.seed,
        rounds=a.rounds,
        horizon=horizon,
        capacity=cap,
        initial_state={k: summarize(v) for k, v in initial.items()}
        if resume
        else summarize(initial["cuda"]),
        history=[],
        lr=a.lr,
        anchor_coef=a.anchor_coef,
        compiled_once=True,
        warmup_updates=1,
    )
    previous = initial.copy()
    print("start", prefix, info["initial_state"], flush=True)
    for index in range(a.rounds + 1):
        seed = a.seed + index
        # Both arms are charged the same measured cost of initial state, keys
        # and fresh noise. CUDA is also charged the replay-wall staging cost.
        torch.cuda.synchronize()
        t = perf_counter()
        first = jg.start(seed, n)
        gen = torch.Generator(device="cuda").manual_seed(seed + 400000)
        noise = (
            torch.empty((horizon, n, 87), device="cuda")
            .exponential_(generator=gen)
            .log_()
            .neg_()
        )
        job = jax.dlpack.from_dlpack(first)
        gumbel = jax.dlpack.from_dlpack(noise)
        dealer = torch.from_dlpack(jg.s.round_state.dealer).int().contiguous()
        jdealer = jax.dlpack.from_dlpack(dealer)
        jax.block_until_ready((jg.s, jg.keys, job, gumbel, jdealer))
        torch.cuda.synchronize()
        shared_s = perf_counter() - t
        row = dict(index=index, seed=seed, shared_s=shared_s)
        if index == 0:
            # Compile once and call the executable directly. Changing the
            # parameter pytree's sharding after update 0 must not trigger a retrace.
            collect = collect.lower(jg.s, jg.keys, job, params, gumbel).compile()
        for side in ("cuda", "jax") if index % 2 == 0 else ("jax", "cuda"):
            cuda = side == "cuda"
            before = capture_cuda(learner) if cuda else capture_jax(params, adam)
            prior = summarize(before)
            assert prior == summarize(previous[side])
            torch.cuda.synchronize()
            start = perf_counter()
            if cuda:
                if frozen is not None:
                    frozen.refresh_(learner.model)
                observed = cg.start(seed, jg)
                cg.index = torch.empty((horizon, n), device="cuda", dtype=torch.int32)
                cg.tick = 0
                torch.cuda.synchronize()
                ready = perf_counter()
                buf, pay, ok = collect_torch(cg, observed, policy, noise, True)
                ticks = len(buf)
                ordinals = cg.index[:ticks]
                torch.cuda.synchronize()
            else:
                ready = perf_counter()
                jb, jp, ok, jo, h, w, ticks = jax.block_until_ready(
                    collect(jg.s, jg.keys, job, params, gumbel)
                )
                buf, pay, ordinals = [torch.from_dlpack(item) for item in (jb, jp, jo)]
            mid = perf_counter()
            assert bool(ok)
            ticks = int(ticks)
            count = int((buf[:ticks, :, 37:124].sum(2) > 0).sum())
            assert 0 < count <= cap
            ids = perm(count, seed + 800000)
            if not cuda:
                padded = torch.full((2, cap), -1, device="cuda", dtype=torch.int32)
                padded[:, :count].copy_(ids)
                order = jax.dlpack.from_dlpack(padded)
                jax.block_until_ready((order, params, adam))
                if index == 0:
                    update = update.lower(
                        params, adam, jb, jp, jdealer, order
                    ).compile()
            torch.cuda.synchronize()
            learn = perf_counter()
            if cuda:
                losses, drift, num = learner.update(buf, pay, cg.dealer, ids)
                torch.cuda.synchronize()
            else:
                params, adam, ls, drift, num = jax.block_until_ready(
                    update(params, adam, jb, jp, jdealer, order)
                )
            end = perf_counter()
            steps = 2 * ((count + MB - 1) // MB)
            assert int(num) == count and float(drift) < 1e-4
            if cuda:
                assert torch.equal(first, observed)
                hist = cg.e.stats()[:, 18:28].sum(0).tolist()
                hands, wins = sum(hist), sum(hist[1:3])
                after = capture_cuda(learner)
                loss = losses.cpu().numpy()
            else:
                hands, wins = int(h), int(w)
                after = capture_jax(params, adam)
                loss = np.asarray(ls).reshape(2, -1)[:, : steps // 2].flatten()
            assert len(loss) == steps and np.isfinite(loss).all()
            state = summarize(after, before)
            assert state["step"] == prior["step"] + steps
            assert all(state[k] != prior[k] for k in ("p", "m", "v"))
            stats = validate(
                buf[:ticks],
                ordinals[:ticks],
                pay,
                hands,
                ids,
                count,
                learner.model,
                None if cuda else params,
                apply,
            )
            out = dict(
                before=prior,
                after=state,
                ticks=ticks,
                decisions=count,
                hands=hands,
                wins=wins,
                init_s=ready - start,
                collect_s=mid - ready,
                order_s=learn - mid,
                learn_s=end - learn,
                total_s=shared_s + end - start,
                updates=steps,
                drift=float(drift),
                mean_loss=float(loss.mean()),
                loss_max_abs=float(abs(loss).max()),
                pay=sha(pay.cpu().numpy()),
                permutation=sha(ids.cpu().numpy()),
                **stats,
            )
            tag = (
                f"{side}-{index}"
                if index in (0, a.rounds // 2, a.rounds)
                else f"{side}-latest"
            )
            saved = write(folder, tag, after)
            if index == a.rounds // 2:
                if cuda:
                    restore_cuda(learner, saved)
                    assert summarize(capture_cuda(learner)) == summarize(after)
                else:
                    params, adam = restore_jax(params, adam, saved)
                    assert summarize(capture_jax(params, adam)) == summarize(after)
                out["restored"] = True
            previous[side] = after
            row[side] = out
            print(
                index,
                side,
                count,
                state["step"],
                *(
                    round(v, 5)
                    for v in (
                        out["total_s"],
                        out["learn_s"],
                        wins / hands,
                        stats["open_seats"] / (4 * hands),
                        stats["approx_kl"],
                        stats["entropy"],
                        float(drift),
                    )
                ),
                flush=True,
            )
            del buf, pay, ordinals, ids
            if not cuda:
                del jb, jp, jo, ls, order, padded
        del first, job, jdealer, noise, gumbel
        info["history"].append(row)
        path.with_suffix(".tmp").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
    path.with_suffix(".tmp").replace(path)
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["resnet", "transformer"])
    p.add_argument("n", type=int)
    p.add_argument("--anchor-coef", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=93011)
    p.add_argument("--root", type=Path, default=Path("open"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument(
        "--resume", type=Path, help="directory with paired CUDA and JAX .npz files"
    )
    p.add_argument("--record", type=Path, help="the corresponding run JSON")
    p.add_argument("--index", type=int, help="checkpoint index, defaults to final")
    args = p.parse_args()
    assert args.rounds >= 2
    run(args)
