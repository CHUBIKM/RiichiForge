"""Native online rollouts and same-buffer learner comparisons on one GPU.

Each pair starts from identical parameters and fresh Adam state. No logged
actions are supplied. Report trajectory differences rather than selecting seeds.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from bridge import setup, Captured
from policy import weights
from online import array, sha, scan_rollout, collect_torch, jax_learner
from ppo import CudaGames, JaxGames, torch
from mahjong.rl.mlp_ppo import GraphPPO, MB, minibatch


def reference_tape(buf):
    """A compact private trace for pairing. Only the digest and counts leave the node."""
    n = buf.shape[1]
    tape = np.empty((len(buf), n, 126), np.int8)
    for i in range(0, len(buf), 32):
        block = buf[i : i + 32, :, :126]
        if isinstance(block, torch.Tensor):
            block = block.to(torch.int8)
        else:
            block = block.astype("int8")
        tape[i : i + 32] = array(block)
    return tape


def snapshot(params, model):
    return np.concatenate(
        [array(params[k]).ravel() for k, _ in model.named_parameters()]
    )


def check_grad(learner, original, buf):
    """Check a real full batch and a short tail against eager autograd before timing."""
    b = buf[: min(len(buf), 32)].reshape(-1, 128)
    b = b[b[:, 37:124].sum(1) > 0][:MB].contiguous()
    assert len(b) == MB
    results = []
    for m in (17, MB):
        learner.reset(original)
        x = b[:m].clone()
        # Exercise clipped / unclipped policy and non-zero value gradients.
        x[:, 126] += torch.linspace(-0.5, 0.5, m, device="cuda")
        x[:, 127] += torch.linspace(-0.4, 0.4, m, device="cuda")
        adv = torch.linspace(-2, 2, m, device="cuda")
        tgt = torch.cos(torch.arange(m, device="cuda").float())
        ids = torch.arange(m - 1, -1, -1, device="cuda")
        ref = deepcopy(original)
        opt = torch.optim.Adam(ref.parameters(), lr=learner.fast.lr, fused=True)
        loss = minibatch(ref, x[ids], adv[ids], tgt[ids])
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in ref.parameters()])
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.5)
        opt.step()
        actual = learner.fast.step(x, adv, tgt, ids)
        grad2 = torch.cat([p.flatten() for p in learner.fast.derivs])
        delta = (grad2 - grad).norm() / grad.norm().clamp_min(1e-8)
        weight = max(
            float((a.detach() - b.detach()).abs().max())
            for a, b in zip(ref.parameters(), learner.model.parameters())
        )
        record = dict(
            n=m,
            loss_error=float((actual - loss.detach()).abs()),
            relative_grad=float(delta),
            max_weight_error=weight,
        )
        print("autograd", record, flush=True)
        assert record["loss_error"] < 1e-4 and float(delta) < 1e-4 and weight < 1e-4
        results.append(record)
    learner.reset(original)
    return results


def run(
    args,
    *,
    fused_transformer=False,
    output=None,
    policy_setup=setup,
    inference_factory=None,
):
    n, kind = args.n, args.kind
    info, model, params, forward = policy_setup(args.dest, kind, n)
    seed = args.seed
    cg, jg = CudaGames(n), JaxGames()
    x = jg.start(seed, n)
    y = cg.start(seed, jg)
    assert torch.equal(x, y)
    start_state = jg.s
    obs = jax.dlpack.from_dlpack(x)
    dealer = jax.dlpack.from_dlpack(cg.dealer)
    torch.manual_seed(seed)
    noise = torch.empty((2048, n, 87), device="cuda").exponential_().log_().neg_()
    # The CUDA and JAX rollouts each choose their own actions using the same noise.
    pilot_model = Captured(model, n)
    pilot, pilot_pay, ok = collect_torch(cg, y, pilot_model, noise, True)
    assert bool(ok)
    ticks = len(pilot)
    count = int((pilot[:, :, 37:124].sum(2) > 0).sum())
    hist = cg.e.stats()[:, 18:28].sum(0).tolist()
    print("pilot", kind, n, ticks, count, hist, flush=True)
    actor = deepcopy(model)
    if fused_transformer:
        actor.fuse_transformer()
    elif kind != "mlp":
        actor.specialize(args.special, split_norm=args.norm)
    learner = GraphPPO(actor, count)
    info["autograd"] = check_grad(learner, model, pilot)
    torch_tape = reference_tape(pilot)
    torch_pay = array(pilot_pay)
    del pilot, pilot_pay, pilot_model
    # Fused collection must reproduce the original actor's pilot trace below.
    # The paired protocol always resets to model before the timed collection.
    # Never reuse a frozen snapshot across real policy updates.
    rollout_model = actor if fused_transformer else model
    if inference_factory is not None:
        rollout_model = inference_factory(rollout_model)
        info["inference_impl"] = type(rollout_model).__name__
    policy = Captured(rollout_model, n)
    noise = noise[:ticks].clone()
    torch.cuda.empty_cache()
    gumbel = jax.dlpack.from_dlpack(noise)
    collect = scan_rollout(jg, forward, report_hands=True)
    init, update = jax_learner(forward, chunk_verify=kind != "mlp")
    opt_state = init(params)

    def permutations(size):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        return torch.stack(
            [torch.randperm(size, device="cuda", generator=rng) for _ in range(2)]
        )

    perms = permutations(count)
    order = jax.dlpack.from_dlpack(perms.int())

    def jax_play():
        return jax.block_until_ready(collect(start_state, jg.keys, obs, params, gumbel))

    jb, jp, ok, jhands, jwins = jax_play()
    assert bool(ok)
    jtrace = reference_tape(jb)
    jpay = array(jp)
    jcount = int((jtrace[:, :, 37:124].sum(2) > 0).sum())
    jorder = (
        order if count == jcount else jax.dlpack.from_dlpack(permutations(jcount).int())
    )
    matched = np.ones(n, bool)
    for t in range(0, ticks, 32):
        matched &= (jtrace[t : t + 32] == torch_tape[t : t + 32]).all((0, 2))
    assert np.array_equal(jpay[matched], torch_pay[matched])
    info.update(
        versions={"cuda": info["cuda"], "jax": info["jax"]},
        seed=seed,
        repeat=args.repeat,
        ticks=ticks,
        permutation=sha(array(perms)),
        matching_games=int(matched.sum()),
        matching_pay=int((jpay == torch_pay).all(1).sum()),
        cuda=dict(
            steps=count,
            hands=sum(hist),
            wins=sum(hist[1:3]),
            trace=sha(torch_tape),
            pay=sha(torch_pay),
        ),
        jax=dict(
            steps=jcount,
            hands=int(jhands),
            wins=int(jwins),
            trace=sha(jtrace),
            pay=sha(jpay),
        ),
        trials=[],
    )
    print(
        "paired",
        kind,
        n,
        info["matching_games"],
        count,
        jcount,
        int(jhands),
        int(jwins),
        flush=True,
    )
    del jb, jp, jtrace, torch_tape
    mode = "norm" if args.norm else "special" if args.special else "train"
    info["split_norm"] = args.norm
    info["specialized_learning"] = args.special
    info["fused_transformer"] = fused_transformer
    path = output if output is not None else args.dest / f"{mode}-{n}.json"
    # Keep the inputs strict, including the discrete trajectory. Record any
    # repeat-to-repeat differences in the convolution/attention reductions.
    reference = {}

    def variation(name, vector):
        first = reference.setdefault(name, vector.copy())
        return float(np.max(np.abs(first - vector)))

    for trial in range(args.repeat + 1):
        row = {}
        for name in ("cuda", "jax") if trial % 2 == 0 else ("jax", "cuda"):
            if name == "cuda":
                learner.reset(model)
                assert weights(learner.model) == info["initial"]
                assert not learner.fast.coeff.any()
                cg.e.reset(
                    seed,
                    policy=False,
                    deck=cg.walls[:, 0].contiguous(),
                    dealer=cg.dealer,
                )
                cg.errors.zero_()
                first = cg.view()
            jax.block_until_ready(
                (params, opt_state, start_state, obs, gumbel, order, jorder)
            )
            torch.cuda.synchronize()
            start = perf_counter()
            if name == "cuda":
                buf, pay, ok = collect_torch(cg, first, policy, noise)
                torch.cuda.synchronize()
            else:
                buf, pay, ok, hands, wins = jax_play()
            mid = perf_counter()
            if name == "cuda":
                losses, drift, size = learner.update(buf, pay, cg.dealer, perms)
                torch.cuda.synchronize()
            else:
                new, losses, drift, size = jax.block_until_ready(
                    update(params, opt_state, buf, pay, dealer, jorder)
                )
            end = perf_counter()
            assert (
                bool(ok) and int(size) == info[name]["steps"] and float(drift) < 1.0e-4
            )
            assert sha(array(pay)) == info[name]["pay"] and len(losses) == 2 * (
                (int(size) + MB - 1) // MB
            )
            if name == "cuda":
                assert cg.e.stats()[:, 18:28].sum(0).tolist() == hist
                post = np.concatenate(
                    [array(v).ravel() for v in learner.model.parameters()]
                )
                assert int(learner.fast.coeff[0]) == len(losses)
            else:
                assert int(hands) == int(jhands) and int(wins) == int(jwins)
                post = snapshot(new, model)
            ls = array(losses)
            assert np.isfinite(ls).all() and np.isfinite(post).all()
            row[name] = dict(
                collect_s=mid - start,
                learn_s=end - mid,
                logp_error=float(drift),
                steps=int(size),
                optimizer_steps=len(losses),
                post=sha(post),
                loss=sha(ls),
            )
            assert sha(reference_tape(buf)) == info[name]["trace"]
            row[name]["repeat_max"] = variation(name, post)
            if name == "cuda":
                # Extra learner-only control: exactly the same dense bytes,
                # behavior log-probs, values, payoffs, permutations and Adam state.
                shared = jax.block_until_ready(
                    (
                        jax.dlpack.from_dlpack(buf),
                        jax.dlpack.from_dlpack(pay.contiguous()),
                    )
                )
                t0 = perf_counter()
                other, lr, err, k = jax.block_until_ready(
                    update(params, opt_state, *shared, dealer, order)
                )
                dt = perf_counter() - t0
                assert int(k) == count and float(err) < 1e-4
                delta = post - snapshot(other, model)
                diff = np.abs(array(lr) - ls)
                assert (
                    np.isfinite(diff).all()
                    and np.isfinite(delta).all()
                    and diff[0] < 1.0e-4
                )
                row["shared"] = dict(
                    jax_s=dt,
                    logp_error=float(err),
                    first_loss_error=float(diff[0]),
                    max_loss_error=float(diff.max()),
                    weight_rmse=float(np.sqrt((delta * delta).mean())),
                    max_weight_error=float(np.abs(delta).max()),
                    post=sha(snapshot(other, model)),
                    repeat_max=variation("shared", snapshot(other, model)),
                )
                del shared, other, lr
            del buf, pay, losses
        print(
            "repeat_max",
            *(row[k]["repeat_max"] for k in ("cuda", "jax", "shared")),
            flush=True,
        )
        print(
            "timed",
            kind,
            n,
            trial,
            *[
                round(row[k][t], 4)
                for k in ("cuda", "jax")
                for t in ("collect_s", "learn_s")
            ],
            round(row["shared"]["jax_s"], 4),
            flush=True,
        )
        info["trials"].append(row)
        path.with_suffix(".tmp").write_text(json.dumps(info, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    cg.e.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("kind")
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=79231)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--special", action="store_true")
    p.add_argument("--norm", action="store_true")
    args = p.parse_args()
    if args.norm and not (args.special and args.kind == "transformer"):
        p.error("--norm requires transformer --special")
    run(args)
