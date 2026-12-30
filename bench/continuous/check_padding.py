"""Independent JAX regression: varying sample counts, optimizer carry and a short tail."""

import json
import jax
import jax.numpy as j
import numpy as np
from online import jax_learner, MB


def check():
    # Lightweight actor with the same action width, masked objective and critic.
    def actor(p, x):
        return x[:, :4] @ p["w"] + p["b"]

    rng = np.random.default_rng(902)
    p = dict(
        w=j.asarray(rng.normal(size=(4, 88)).astype("float32") * 0.1), b=j.zeros(88)
    )
    n, t = 64, 192
    pay = j.asarray(rng.integers(5000, 50000, size=(n, 4), dtype=np.int32))
    dealer = j.arange(n, dtype=j.int32) % 4
    init, padded = jax_learner(actor, chunk_verify=True, continuous=True)
    _, exact = jax_learner(actor, chunk_verify=True)
    state = init(p)
    step = 0
    records = []
    for count in (MB + 17, MB - 5, MB):
        live = np.arange(t * n) < count
        x = np.zeros((n * t, 128), np.float32)
        x[live, :4] = rng.normal(size=(count, 4))
        x[live, 37:42] = 1.0
        x[live, 124] = rng.integers(4, size=count)
        x[live, 125] = rng.integers(5, size=count)
        v = actor(p, j.asarray(x[live, :124]))
        lp = jax.nn.log_softmax(v[:, :5], -1)
        x[live, 126] = np.asarray(lp)[np.arange(count), x[live, 125].astype(int)]
        x[live, 127] = np.asarray(v[:, 87])
        b = j.asarray(x.reshape(t, n, 128))
        ids = j.asarray(
            np.stack([rng.permutation(count), rng.permutation(count)]), j.int32
        )
        full = j.pad(ids, ((0, 0), (0, 2 * MB - count)), constant_values=-1)
        ref, lr, drift0, m = exact(p, state, b, pay, dealer, ids)
        p, state, loss, drift, k = padded(p, state, b, pay, dealer, full)
        assert int(m) == int(k) == count
        valid = np.asarray(loss).reshape(2, -1)[:, : len(lr) // 2].flatten()
        step += len(lr)
        assert int(state[1][0].count) == step
        assert (
            np.max(
                np.abs(np.asarray(loss).reshape(2, -1)[:, len(lr) // 2 :]), initial=0
            )
            == 0
        )
        err = max(float(j.abs(p[key] - ref[key]).max()) for key in p)
        diff = float(np.abs(valid - np.asarray(lr)).max())
        assert err < 1e-5 and diff < 1e-5 and max(float(drift0), float(drift)) < 1e-4
        records.append(dict(count=count, adam=step, max_weights=err, max_loss=diff))
    return records


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(check(), indent=2))
