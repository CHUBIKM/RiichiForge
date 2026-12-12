"""Public, non-learned per-candidate inputs for an optional residual policy head."""

from functools import lru_cache
import torch


@lru_cache(maxsize=4)
def _encoder(device):
    from ..cuda_discard import CudaDiscard

    return CudaDiscard(device)


def reference(obs, candidates):
    """Portable specification. Only reads planes from the public observation."""
    n, width, _ = candidates.shape
    t = candidates[:, :, 12:46].argmax(2)

    def plane(ch):
        return obs[:, ch, :].gather(1, t)

    f = candidates.transpose(1, 2)
    cut = f[:, 0] + f[:, 1]
    rank = sum((4 - j) * plane(48 + j) for j in range(4)) * cut
    u = sum(j * plane(56 + j) for j in range(8)) * cut
    best = (rank * 8 + u).amax(1, keepdim=True)
    distance = best.div(8, rounding_mode="floor")
    top = (rank == distance) * cut
    bonus = (t >= 31) | (plane(36) != 0) | (plane(37) != 0)
    ready = obs[:, 53:56, 0]
    danger = 0
    for p in range(3):
        seen = sum(plane(18 + p * 6 + j) for j in range(6))
        danger = danger + ready[:, p : p + 1] * (seen == 0)
    remain = obs[:, 46, :1]
    call = f[:, 9] + f[:, 10] + f[:, 11]
    features = (
        cut * (rank - distance),
        top,
        top * (u - best.remainder(8)),
        cut * (rank == 4),
        cut * (u == 0),
        cut * 5 * plane(9),
        cut * f[:, 46],
        cut * (t >= 27),
        cut * (t < 27) * ((t % 9 == 0) | (t % 9 == 8)),
        cut * bonus,
        cut * plane(1),
        cut * plane(2),
        f[:, 1],
        f[:, 1] * remain,
        cut * danger,
        cut * danger * (distance < 3),
        f[:, 3] + f[:, 4],
        f[:, 6],
        f[:, 9],
        f[:, 10],
        f[:, 11],
        f[:, 10] * bonus,
        call * ready.sum(1, keepdim=True),
        call * remain,
    )
    return torch.stack(features, dim=2)


def action_features(obs, candidates):
    if obs.is_cuda:
        return _encoder(obs.device).tile_features(obs.contiguous(), candidates.contiguous())
    return reference(obs, candidates)
