"""Standalone CUDA collection for full red_4p matches. No JAX or Slurm dependency."""

import torch
from mahjong.rl.cuda_arena import CudaArena
from mahjong.rl.models.fast_inference import PolicyGraph

CHUNK = 32
HORIZON = 2304


class Rollout:
    def __init__(self, n, model):
        self.e = CudaArena(n, rules="mahjax_red_4p")
        self.policy = PolicyGraph(model, n)
        self.dealer = torch.arange(n, device="cuda", dtype=torch.int32) % 4
        self.buf = torch.empty((HORIZON, n, 128), device="cuda")
        self.index = torch.empty((HORIZON, n), device="cuda", dtype=torch.int32)
        self.noise = torch.empty((CHUNK, n, 87), device="cuda")
        self.red = torch.tensor([4, 13, 22], device="cuda")
        ids = torch.arange(87, device="cuda")
        self.cols, self.shift = 91 + (ids >> 5), ids % 32
        self.tables = torch.arange(n, device="cuda")

    @torch.no_grad()
    def collect(self, s):
        f = self.e.reset(s, policy=False)
        gen = torch.Generator(device="cuda").manual_seed(s + 400000)
        for start in range(0, HORIZON, CHUNK):
            self.noise.exponential_(generator=gen).log_().neg_()
            for t, noise in enumerate(self.noise.unbind(), start):
                self.index[t].copy_(f[:, 90])
                mask = (f.index_select(1, self.cols) >> self.shift) & 1
                valid = mask.any(1).bool()
                hand = f[:, :34] & 7
                red = (f.index_select(1, self.red) >> 24) & 7
                hand[:, self.red] -= red
                x = torch.cat((hand, red, mask), 1).float()
                x[:, 37] += ~valid
                y = self.policy(x)
                logits = y[:, :87].masked_fill(x[:, 37:] == 0, -torch.inf)
                a = (logits + noise).argmax(1)
                lp = logits.log_softmax(1)[self.tables, a]
                row = torch.cat(
                    (x, f[:, 89:90], a[:, None], lp[:, None], y[:, 87:88]), 1
                )
                self.buf[t].copy_(row.masked_fill_(~valid[:, None], 0.0))
                self.e.step_ids(a)
            stats = self.e.stats()
            if bool(stats[:, 1].all()):
                break
        if not bool(stats[:, 1].all()) or bool(stats[:, 0].any()):
            raise RuntimeError(
                f"unsettled tables: {(stats[:, 1] == 0).sum()}, errors: {stats[:, 0].unique()}"
            )
        count = int(stats[:, 2].sum())
        pay = stats[:, 6:10].contiguous()
        assert (pay.sum(1) == 100000).all()
        return self.buf[: t + 1], pay, count


def shuffle(count, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.stack(
        [torch.randperm(count, generator=g, device="cuda") for _ in range(2)]
    )


@torch.no_grad()
def metrics(learner, buf, ordinals, ids, hands):
    n = buf.size(1)
    count = ids.size(1)
    flat = learner.b[:count]
    assert torch.stack([torch.isfinite(m).all() for m in flat.split(65536)]).all()
    a = flat[:, 125].long()
    assert (flat.gather(1, (37 + a)[:, None]) == 1).all()
    ix = (buf[:, :, 37:124].sum(2).flatten() > 0).nonzero().flatten()
    assert len(ix) == count
    calls = (a >= 75) & (a <= 83)
    loc = ix[calls]
    seat = flat[calls, 124].long()
    # A unique (table, hand, seat) counts once even on repeated calls.
    k = ((loc % n) * 256 + ordinals.flatten()[loc].long()) * 4 + seat
    opened = int(torch.count_nonzero(torch.bincount(k)))
    assert 0 <= opened <= 4 * hands
    counts = torch.bincount(a, minlength=87).tolist()
    probe = flat[ids[0, :32768]]
    x = probe[:, :124].contiguous()
    logits = learner.model(x)
    lp = logits[:, :87].masked_fill(x[:, 37:] == 0, -torch.inf).log_softmax(1)
    ratio = lp.gather(1, probe[:, 125:126].long()).flatten() - probe[:, 126]
    entropy = -(lp.exp() * lp.masked_fill(x[:, 37:] == 0, 0.0)).sum(1)
    return dict(
        open_seats=opened,
        chi=sum(counts[78:84]),
        pon=sum(counts[75:77]),
        kan=counts[77],
        riichi=counts[72],
        probe=len(probe),
        approx_kl=float((ratio.expm1() - ratio).mean()),
        clip_fraction=float((ratio.expm1().abs() > 0.2).float().mean()),
        entropy=float(entropy.mean()),
        value_rms=float(logits[:, 87].square().mean().sqrt()),
    )
