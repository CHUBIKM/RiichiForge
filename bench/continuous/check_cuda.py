"""Runtime comparison of dense GAE vs the sorted implementation, including odd tails."""

import json

import torch
from mahjong.rl.mlp_ppo import GraphPPO, prepare
from mahjong.rl.models.paired import TilePolicy


def check_anchor(kernels, n):
    z = torch.randn((n, 88), device="cuda", requires_grad=True)
    ref = torch.randn_like(z)
    ids = torch.randperm(n, device="cuda")
    m = torch.zeros((n, 128), device="cuda")
    mask = torch.rand((n, 87), device="cuda") < 0.23
    a = torch.randint(87, (n,), device="cuda")
    i = torch.arange(n, device="cuda")
    mask[i, a] = True
    m[:, 37:124] = mask
    m[:, 125] = a
    m[:, 126] = torch.randn(n, device="cuda") - 3
    m[:, 127] = torch.randn(n, device="cuda")
    adv = torch.randn(n, device="cuda")
    target = torch.randn(n, device="cuda")
    p = z[:, :87].masked_fill(~mask, -torch.inf).log_softmax(1)
    q = ref[:, :87].masked_fill(~mask, -torch.inf).log_softmax(1).contiguous()
    ratio = (p[i, a] - m[:, 126]).exp()
    clipped = torch.minimum(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids])
    v = z[:, 87]
    old = m[:, 127]
    loss_v = torch.maximum(
        (v - target[ids]) ** 2, (old + (v - old).clamp(-0.2, 0.2) - target[ids]) ** 2
    )
    log_policy = p.masked_fill(~mask, 0.0)
    reg = (
        p.exp() * (0.01 * log_policy + 0.2 * (log_policy - q.masked_fill(~mask, 0.0)))
    ).sum(1)
    expected = (-clipped + 0.25 * loss_v + reg).mean()
    expected.backward()
    rows = torch.empty(n, device="cuda")
    actual = torch.empty_like(z)
    kernels.call(
        "ppo_grad_anchor", n * 32, m, z, ids, adv, target, rows, actual, n, q, 0.2
    )
    rel = float((actual - z.grad).norm() / z.grad.norm())
    diff = float((rows.mean() - expected.detach()).abs())
    assert rel < 1e-5 and diff < 1e-5
    return dict(n=n, grad=rel, loss=diff)


def main():
    torch.manual_seed(31911)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    model = TilePolicy("resnet").specialize().pack_for_training().cuda()
    learner = GraphPPO(model, 16384, streaming=True, lr=3e-5)
    cases = []
    for n in (1, 3, 31, 32, 33, 257):
        t = 37
        b = learner.b
        live = torch.rand((t, n), device=device) > 0.25
        live[0] = True
        live[-1] = False
        _, lanes = torch.where(live)
        count = len(lanes)
        b[:count, 124] = torch.randint(4, (count,), device=device).float()
        b[:count, 127] = torch.randn(count, device=device)
        pay = torch.randint(20, 30, (n, 4), device=device, dtype=torch.int32) * 1000
        dealer = torch.arange(n, device=device).int() % 4
        learner.arena.n = n
        adv, target = prepare(learner.arena, b[:count], lanes, pay, dealer)
        learner._table_targets(live, pay, dealer, count)
        assert torch.equal(learner.adv[:count], adv) and torch.equal(
            learner.target[:count], target
        )
        cases.append([n, count])
    # Explicit learning rate must reach the captured Adam update.
    ref = torch.nn.Parameter(learner.fast.vec.detach().clone())
    opt = torch.optim.Adam([ref], lr=3e-5, fused=True)
    for _ in range(5):
        g = learner.fast.grad.normal_()
        ref.grad = g.clone()
        torch.nn.utils.clip_grad_norm_([ref], 0.5)
        opt.step()
        learner.fast.apply(torch.ones((), device=device))
    assert int(learner.fast.coeff[0]) == 5
    err = float((ref.detach() - learner.fast.vec).abs().max())
    assert err < 1e-6
    print(
        json.dumps(
            dict(
                gae=cases,
                adam_steps=5,
                max_parameter_error=err,
                anchor=[check_anchor(learner.fast.kernels, n) for n in (1, 17, 8192)],
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
