"""Batched four-seat decision API. Only the CUDA path imports PyTorch."""

import ctypes as ct
from weakref import WeakKeyDictionary
import numpy as np
import mahjong_core as core

API_VERSION = 1
_PROFILES = {
    "red_4p": "mahjax_red_4p",
    "mahjax_red_4p": "mahjax_red_4p",
    "mahjong_soul": "mahjong_soul",
}
_LENGTH = {"single": 1, "east": 4, "half": 8}


class _Snapshot:
    """Only the owning environment can resolve the opaque handle."""


class VectorEnv:
    """Synchronous vector environment with same-step per-table auto-reset.

    Actions are always global IDs, including sole prompts and optional wins.
    Outputs are independent of subsequent steps. Use one thread and one CUDA
    stream per instance. Snapshots include private information and RNG state.
    """

    num_actions = 87
    num_players = 4
    version = API_VERSION

    def __init__(
        self,
        rules,
        *,
        device="cpu",
        num_envs=1,
        round_mode="half",
        auto_reset=False,
        reward="score",
        max_steps=None,
        workers=1,
    ):
        if rules not in _PROFILES or round_mode not in _LENGTH:
            raise ValueError("unsupported four-player rules or round mode")
        if type(num_envs) is not int or not 1 <= num_envs <= 65536:
            raise ValueError("num_envs must be in [1, 65536]")
        if type(workers) is not int or not 1 <= workers <= 256:
            raise ValueError("workers must be in [1, 256]")
        if reward not in ("score", "rank") or type(auto_reset) is not bool:
            raise ValueError("expected reward='score' or 'rank' and boolean auto_reset")
        if max_steps is not None and (type(max_steps) is not int or not 1 <= max_steps < 2**31):
            raise ValueError("max_steps must be a positive int32")
        self.rules = _PROFILES[rules]
        self.round_mode = round_mode
        self.auto_reset = auto_reset
        self.reward = reward
        self.num_envs = n = num_envs
        self.max_steps = max_steps
        self._soul = int(self.rules == "mahjong_soul")
        self._length = _LENGTH[round_mode]
        self._snapshots = WeakKeyDictionary()
        self._cuda = str(device) != "cpu"
        self._closed = False
        if self._cuda:
            if not (
                str(device) == "cuda"
                or (str(device).startswith("cuda:") and str(device)[5:].isdigit())
            ):
                raise ValueError("expected cpu, cuda or cuda:index")
            if workers != 1:
                raise ValueError("workers applies only to CPU")
            import torch
            from mahjong.rl.cuda_arena import CudaArena

            self._xp = torch
            # Compile the staged ID adapter for either rule preset.
            self._native = CudaArena(n, device=device, rules="mahjax_red_4p")
            self.device = self._native.device
            self._frames = self._native.frames
            self._status = torch.empty((n, 32), device=self.device, dtype=torch.int32)
            self._all = torch.ones(n, device=self.device, dtype=torch.bool)
            self._red = torch.tensor([4, 13, 22], device=self.device)
            self._ids = torch.arange(87, device=self.device, dtype=torch.int32)
            self._reset(self._all, 0, None, None)
        else:
            self._xp = np
            self.device = "cpu"
            self._native = core._CpuBatch(n, workers, self._soul, self._length)
            self._frames, self._status = self._native.observe()
            self._all = np.ones(n, dtype=bool)
            self._red = np.array([4, 13, 22])
            self._ids = np.arange(87, dtype=np.int32)

    def _check(self):
        if self._closed:
            raise RuntimeError("environment is closed")
        if self._cuda and self._xp.cuda.current_stream(self.device) != self._native.stream:
            raise RuntimeError("active CUDA stream changed")

    def _array(self, x, dtype, name, width=None):
        shape = (self.num_envs,) if width is None else (self.num_envs, width)
        if self._cuda:
            if (
                not isinstance(x, self._xp.Tensor)
                or x.device != self.device
                or x.dtype != getattr(self._xp, dtype)
            ):
                raise ValueError(f"{name} must be a {dtype} tensor on {self.device}")
            x = x.contiguous()
        else:
            if not isinstance(x, np.ndarray) or x.dtype != np.dtype(dtype):
                raise ValueError(f"{name} must be a {dtype} NumPy array")
            x = np.require(x, requirements=["C", "A"])
        if tuple(x.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        return x

    def _copy(self, x):
        return x.clone() if self._cuda else x.copy()

    def _reset(self, mask, seed, deck, dealer):
        if self._cuda:
            self._native._launch(
                "vector_reset",
                self._native.state,
                self._frames,
                self._status,
                self.num_envs,
                ct.c_uint64(seed or 0),
                int(seed is None),
                self._soul,
                self._length,
                mask,
                deck if deck is not None else ct.c_void_p(),
                dealer if dealer is not None else ct.c_void_p(),
            )
        else:
            self._frames, self._status = self._native.reset(
                seed or 0, seed is None, mask, deck, dealer
            )

    def reset(self, seed=None, *, mask=None, deck=None, dealer=None):
        """A seed restarts selected streams. Without one, advance them by one episode.

        An optional deck uses MahJax's 136-tile layout for the initial hand.
        Explicit decks and dealers are validated before any row changes.
        """
        self._check()
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("seed must be uint64")
        mask = self._all if mask is None else self._array(mask, "bool", "mask")
        if dealer is not None:
            dealer = self._array(dealer, "int32", "dealer")
            if self._cuda and not bool(((dealer >= 0) & (dealer < 4)).all()):
                raise ValueError("invalid dealer")
        if deck is not None:
            deck = self._array(deck, "int8", "deck", 136)
            if self._cuda:
                if not bool(((deck >= 0) & (deck < 37)).all()):
                    raise ValueError("invalid tile")
                t = self._xp
                freq = t.zeros((self.num_envs, 37), dtype=t.int32, device=self.device)
                freq.scatter_add_(1, deck.long(), t.ones_like(deck, dtype=t.int32))
                expected = t.full_like(freq, 4)
                expected[:, 34:] = 1
                expected[:, self._red] = 3
                if not t.equal(freq, expected):
                    raise ValueError("invalid deck inventory")
        self._reset(mask, seed, deck, dealer)
        return self.observe()

    def _view(self):
        f = self._copy(self._frames)
        s = self._status
        hand = f[:, :34] & 7
        red = (f[:, self._red] >> 24) & 7
        hand[:, self._red] -= red
        hand = self._xp.cat((hand, red), 1) if self._cuda else np.concatenate((hand, red), axis=1)
        ids = self._ids
        legal = ((f[:, 91 + (ids >> 5)] >> (ids % 32)) & 1) != 0
        obs = dict(
            hand=hand,
            visible=(f[:, :34] >> 3) & 7,
            scores=self._copy(s[:, 6:10]),
            current_player=self._copy(s[:, 30]),
            last_draw=f[:, 95],
            frame=f,
        )
        return obs, legal

    def observe(self):
        """Return current public observations and legal actions without advancing."""
        self._check()
        obs, legal = self._view()
        return obs, dict(
            legal_action_mask=legal,
            error=self._copy(self._status[:, 0]),
            steps=self._copy(self._status[:, 2]),
            hands=self._copy(self._status[:, 3]),
        )

    def policy_inputs(self):
        """Expand current frames for the built-in actor. Map chosen slots via action_ids."""
        self._check()
        f = self._frames
        ids = self._ids
        legal = ((f[:, 91 + (ids >> 5)] >> (ids % 32)) & 1) != 0
        if self._cuda:
            t = self._xp
            slots = t.sort(t.where(legal, ids, 87), dim=1).values[:, :32]
            mask = slots != 87
            obs, candidates, context, _, _, _ = self._native.encoder.expand(f, 32)
            candidates.masked_fill_(~mask[:, :, None], 0)
            obs.masked_fill_(~mask[:, :1, None], 0)
            action_ids = slots.masked_fill(~mask, -1).long()
        else:
            slots = np.sort(np.where(legal, ids, 87), axis=1)[:, :32]
            mask = slots != 87
            action_ids = np.where(mask, slots, -1).astype(np.int64)
            obs = self._native.policy_observation().transpose(0, 2, 1).copy()
            candidates = np.zeros((self.num_envs, 32, 47), np.float32)
            context = f[:, 45:61].view(np.float32).copy()
            lane, pos = np.nonzero(mask)
            code = (f[lane, 62 + pos // 2] >> (16 * (pos % 2))) & 65535
            candidates[lane, pos, code & 15] = 1
            tile = (code >> 4) & 255
            good = tile < 34
            candidates[lane[good], pos[good], 12 + tile[good]] = 1
            candidates[lane, pos, 46] = (code & 4096) != 0
            candidates[lane, pos, 5] = (code & 8192) != 0
        return dict(
            observation=obs,
            candidates=candidates,
            context=context,
            mask=mask,
            action_ids=action_ids,
        )

    def observe_privileged(self):
        """Training-only absolute seat counts. Never expose these to deployment policies."""
        self._check()
        if self._cuda:
            x = self._xp.empty((self.num_envs, 182), device=self.device, dtype=self._xp.int32)
            self._native._launch("vector_privileged", self._native.state, x, self.num_envs)
        else:
            x = self._native.privileged()
        return {"hands": x[:, :148].reshape(self.num_envs, 4, 37), "live_counts": x[:, 148:]}

    def step(self, actions):
        """Return obs, four-seat rewards, terminated, truncated and transition info."""
        self._check()
        a = self._array(actions, "int64", "actions")
        before = self._status
        if self._cuda:
            self._status = self._xp.empty_like(before)
            self._native._launch(
                "vector_step",
                self._native.state,
                self._frames,
                self._status,
                self.num_envs,
                a,
                self.max_steps or 0,
            )
        else:
            self._frames, self._status = self._native.step(a, self.max_steps or 0)
        s = self._status
        valid = (before[:, 0] == 0) & (before[:, 1] == 0)
        terminated = s[:, 1] != 0
        truncated = s[:, 0] != 0
        done = terminated | truncated
        if self.reward == "score":
            rewards = (s[:, 6:10] - before[:, 6:10]) * 0.01
        else:
            rewards = ((3 - 2 * s[:, 10:14]) / 3.0) * (terminated & valid)[:, None]
        rewards = rewards.float() if self._cuda else rewards.astype(np.float32)
        info = dict(
            error=self._copy(s[:, 0]),
            steps=self._copy(s[:, 2]),
            hands=self._copy(s[:, 3]),
            scores=self._copy(s[:, 6:10]),
            ranks=self._xp.where(terminated[:, None], s[:, 10:14], -1),
            valid=valid & ((s[:, 0] == 0) | (s[:, 0] == 13)),
        )
        if self.auto_reset:
            # No host poll even when no table has finished. Keep outgoing scores and ranks.
            self._reset(done, None, None, None)
        obs, info["legal_action_mask"] = self._view()
        return obs, rewards, terminated, truncated, info

    def snapshot(self):
        """Opaque, in-memory branch point for this instance only, including RNG streams."""
        self._check()
        state = (
            (self._native.state.clone(), self._frames.clone(), self._status.clone())
            if self._cuda
            else self._native.snapshot()
        )
        handle = _Snapshot()
        self._snapshots[handle] = state
        return handle

    def restore(self, snapshot):
        self._check()
        if not isinstance(snapshot, _Snapshot) or snapshot not in self._snapshots:
            raise ValueError("snapshot belongs to a different environment")
        if self._cuda:
            for dest, source in zip(
                (self._native.state, self._frames, self._status), self._snapshots[snapshot]
            ):
                dest.copy_(source)
        else:
            self._native = self._snapshots[snapshot].snapshot()
            self._frames, self._status = self._native.observe()
        return self.observe()

    def close(self):
        if not self._closed:
            if self._cuda:
                self._native.close()
            self._snapshots.clear()
            self._closed = True
            self._native = self._status = self._frames = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()


def make(
    rules="red_4p",
    *,
    device="cpu",
    num_envs=1,
    round_mode="half",
    auto_reset=False,
    reward="score",
    max_steps=None,
    workers=1,
):
    """Create a four-seat vector environment. NumPy on CPU, PyTorch on CUDA."""
    return VectorEnv(
        rules,
        device=device,
        num_envs=num_envs,
        round_mode=round_mode,
        auto_reset=auto_reset,
        reward=reward,
        max_steps=max_steps,
        workers=workers,
    )
