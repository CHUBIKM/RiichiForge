"""Canonical named FP32 parameters and Adam moments for each independent learner."""

import hashlib
import numpy as np


def digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def capture_cuda(learner):
    fast = learner.fast
    assert not bool(fast.coeff[4])
    out = {"step": np.array(int(fast.coeff[0]), np.int64)}
    for group, vec in (("p", fast.vec), ("m", fast.mean), ("v", fast.square)):
        offset = 0
        for name, t in learner.model.named_parameters():
            out[f"{group}/{name}"] = (
                vec[offset : offset + t.numel()]
                .as_strided(t.shape, t.stride())
                .detach()
                .cpu()
                .numpy()
                .copy()
            )
            offset += t.numel()
        assert offset == vec.numel()
    return out


def capture_jax(params, state):
    adam = state[1][0]
    return {
        "step": np.array(int(adam.count), np.int64),
        **{
            f"{group}/{k}": np.asarray(v)
            for group, d in (("p", params), ("m", adam.mu), ("v", adam.nu))
            for k, v in d.items()
        },
    }


def check_state(values, expected):
    if set(values) != set(expected):
        raise ValueError("unexpected checkpoint keys")
    for name, ref in expected.items():
        arr = values[name]
        if (
            arr.shape != ref.shape
            or arr.dtype != ref.dtype
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"invalid checkpoint field {name}")
        if name.startswith("v/") and (arr < 0).any():
            raise ValueError("negative Adam second moment")
    if not 0 <= int(values["step"]) < 2**24:
        raise ValueError("step outside exact CUDA counter range")


def load_pair(root, index, log, template):
    out = {}
    for side in ("cuda", "jax"):
        with np.load(root / f"{side}-{index}.npz", allow_pickle=False) as f:
            data = {key: f[key] for key in f.files}
        check_state(data, template)
        src = log["history"][index][side]["after"]
        # The arrays are compared byte-for-byte by SHA-256. BLAS may round
        # their diagnostic FP64 norms differently on a different host.
        observed = summarize(data)
        if any(src[k] != observed[k] for k in ("p", "m", "v", "step")) or any(
            not np.isclose(src[k], observed[k], rtol=1e-12, atol=0.0)
            for k in ("p_norm", "m_norm", "v_norm")
        ):
            raise ValueError(f"{side} checkpoint differs from the recorded update")
        out[side] = data
    return out


def restore_cuda(learner, values):
    import torch

    fast = learner.fast
    check_state(values, capture_cuda(learner))
    step = int(values["step"])
    with torch.no_grad():
        for g, vec in (("p", fast.vec), ("m", fast.mean), ("v", fast.square)):
            offset = 0
            for name, t in learner.model.named_parameters():
                view = vec[offset : offset + t.numel()].as_strided(t.shape, t.stride())
                view.copy_(torch.from_numpy(values[f"{g}/{name}"]))
                offset += t.numel()
        fast.coeff.zero_()
        fast.coeff[0] = step


def restore_jax(template, state, values):
    import jax.numpy as j

    check_state(values, capture_jax(template, state))
    clip, (adam, lr) = state

    def entries(g):
        return {name: j.asarray(values[f"{g}/{name}"]) for name in template}

    adam = adam._replace(
        count=j.int32(int(values["step"])), mu=entries("m"), nu=entries("v")
    )
    return entries("p"), (clip, (adam, lr))


def summarize(data, previous=None):
    r = {"step": int(data["step"])}
    for group in ("p", "m", "v"):
        keys = sorted(k for k in data if k.startswith(group + "/"))
        assert keys and all(data[k].dtype == np.float32 for k in keys)
        flat = np.concatenate([data[k].ravel() for k in keys])
        if not np.isfinite(flat).all() or (group == "v" and flat.min() < 0):
            raise FloatingPointError(group)
        r[group] = digest([flat])
        r[group + "_norm"] = float(np.linalg.norm(flat.astype(np.float64)))
        if group == "p" and previous is not None:
            old = np.concatenate([previous[k].ravel() for k in keys]).astype(np.float64)
            r["relative_change"] = float(
                np.linalg.norm(flat - old) / np.linalg.norm(old)
            )
    return r


def write(folder, tag, data):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (tag + ".npz")
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data)
    path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        check = {k: saved[k] for k in saved.files}
    assert summarize(check) == summarize(data)
    return check
