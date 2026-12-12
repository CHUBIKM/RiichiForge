"""Minimal CPU PPO self-play on complete East-South matches.

Rollouts are on-policy within each update, grouped by seat AND match for GAE.
Optional frozen GRP potential shaping and annealed oracle guiding are training-only. All
seats share a frozen behavior model while collecting one update. This is a
training baseline, not a claim of game-theoretic convergence or playing strength.
"""

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

import mahjong_core as core
from .env import MATCH_CONTEXT_VERSION, MatchEnv, hand_seed
from .models import CANDIDATE_DIM, PolicyNetwork
from .models.global_critic import GlobalCritic
from .models.oracle import OracleGuidedPolicy, oracle_keep_probability
from .sampling import MAX_CANDIDATES, MultiprocessSampler, sample_serial
from .grp import load_grp_bundle, potential_rewards, round_features
from .rewards import STYLE_PRESETS, STYLE_REWARD_VERSION, assign_style_rewards, style_hand_rewards, validate_style

CHECKPOINT_VERSION = 4


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 0
    channels: int = 16
    blocks: int = 2
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    epochs: int = 2
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    matches_per_update: int = 1
    three_player: bool = False
    lookahead: bool = True
    style: tuple[float, float, float] = (1.0, 1.0, 1.0)
    max_hands: int = 256
    torch_threads: int = 1
    num_workers: int = 0
    envs_per_worker: int = 1
    worker_timeout: float = 30.0
    grp_checkpoint: str | None = None
    grp_scale: float = 1.0
    oracle_anneal_updates: int = 0
    style_reward_scale: float = 0.0
    style_sampling: str = 'fixed'
    verify_behavior_prob: bool = True
    device: str = 'cpu'
    amp_dtype: str = 'none'
    compile_backbone: bool = False
    global_critic: bool = False
    cuda_lookahead: bool = False
    cuda_graph: bool = False
    cuda_tensor_core: bool = False
    cuda_update_graph: bool = False
    cuda_table_threads: int = 0
    cuda_pipeline: int = 1
    cuda_tail_graphs: int = 0
    cuda_tables: bool = False
    fp32_projection: bool = False
    tile_head_lr: float = 0.0

    def __post_init__(self):
        for name in ('channels', 'blocks', 'epochs', 'minibatch_size', 'matches_per_update', 'max_hands', 'torch_threads', 'envs_per_worker'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.seed, int) or not 0 <= self.seed < (1 << 63):
            raise ValueError('seed must be in [0,2**63)')
        for name in ('gamma', 'gae_lambda'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        for name in ('learning_rate', 'max_grad_norm', 'clip_ratio', 'target_kl'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('num_workers', 'oracle_anneal_updates'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not math.isfinite(self.worker_timeout) or self.worker_timeout <= 0:
            raise ValueError('worker timeout must be positive and finite')
        if not math.isfinite(self.grp_scale) or self.grp_scale < 0:
            raise ValueError('GRP scale must be nonnegative and finite')
        if self.grp_checkpoint is not None and not isinstance(self.grp_checkpoint, str):
            raise ValueError('GRP checkpoint must be a path string or None')
        if self.clip_ratio >= 1:
            raise ValueError('clip_ratio must be smaller than one')
        for name in ('value_coef', 'entropy_coef'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be nonnegative and finite')
        validate_style(self.style)
        if self.style_sampling not in ('fixed','balanced'):
            raise ValueError('style_sampling must be fixed or balanced')
        if not math.isfinite(self.style_reward_scale) or self.style_reward_scale < 0:
            raise ValueError('style reward scale must be finite and nonnegative')
        if not isinstance(self.verify_behavior_prob, bool):
            raise ValueError('verify_behavior_prob must be bool')
        if not isinstance(self.device, str) or not self.device:
            raise ValueError('device must be a non-empty string')
        if self.amp_dtype not in ('none', 'fp16', 'bf16', 'auto'):
            raise ValueError('amp_dtype must be one of none, fp16, bf16, auto')
        if not isinstance(self.compile_backbone, bool):
            raise ValueError('compile_backbone must be bool')
        if not math.isfinite(self.tile_head_lr) or self.tile_head_lr < 0:
            raise ValueError("tile_head_lr must be finite and nonnegative")
        if self.tile_head_lr and (not self.lookahead or self.three_player or self.compile_backbone
                                  or self.oracle_anneal_updates or self.global_critic):
            raise ValueError("tile head requires four-player public uncompiled lookahead")
        if not isinstance(self.fp32_projection, bool):
            raise ValueError('fp32_projection must be bool')
        if not isinstance(self.cuda_tables, bool) or (self.cuda_tables and (
                not self.cuda_graph or not self.cuda_lookahead)):
            raise ValueError('cuda_tables requires cuda_graph and cuda_lookahead')
        if (type(self.cuda_tail_graphs) is not int or not 0 <= self.cuda_tail_graphs <= 128
                or (self.cuda_tail_graphs and not self.cuda_graph)):
            raise ValueError('cuda_tail_graphs requires cuda_graph and a count in [0,128]')
        if not isinstance(self.cuda_update_graph, bool) or (self.cuda_update_graph and not self.cuda_tensor_core):
            raise ValueError('cuda_update_graph requires cuda_tensor_core')
        if (type(self.cuda_pipeline) is not int or not 1<=self.cuda_pipeline<=16 or
                (self.cuda_pipeline>1 and not self.cuda_table_threads)):
            raise ValueError('cuda_pipeline requires packed tables and 1 to 16 groups')
        if (type(self.cuda_table_threads) is not int or not 0 <= self.cuda_table_threads <= 128
                or (self.cuda_table_threads and not self.cuda_tensor_core)):
            raise ValueError('cuda_table_threads requires cuda_tensor_core and a count in [0,128]')
        if not isinstance(self.cuda_tensor_core, bool) or (self.cuda_tensor_core and (
                not self.cuda_tables or self.channels != 64 or self.style_sampling != 'fixed'
                or self.compile_backbone or self.amp_dtype != 'none' or self.cuda_tail_graphs)):
            raise ValueError('cuda_tensor_core requires 64 channels, fixed style, native CUDA tables, '
                             'no extra AMP, tail caches or compile_backbone')
        if not isinstance(self.cuda_graph, bool) or (self.cuda_graph and (
                not self.device.startswith(('cuda', 'auto')) or self.global_critic or self.oracle_anneal_updates)):
            raise ValueError('cuda_graph requires CUDA and the public actor/critic')
        if not isinstance(self.cuda_lookahead, bool) or (self.cuda_lookahead and (
                self.three_player or not self.lookahead or not self.device.startswith(('cuda', 'auto')))):
            raise ValueError('cuda_lookahead requires four-player lookahead on CUDA')
        if not isinstance(self.global_critic, bool):
            raise ValueError('global_critic must be bool')


@dataclass
class Sample:
    observation: np.ndarray
    candidates: np.ndarray
    context: np.ndarray
    style: np.ndarray
    action: int
    old_log_prob: float
    old_value: float
    reward: float = 0.0
    terminal: bool = False
    advantage: float = 0.0
    target: float = 0.0
    hand_number: int = 0
    base_reward: float = 0.0
    potential: float = 0.0
    rank_reward: float = 0.0
    style_reward: float = 0.0
    oracle: np.ndarray | None = None
    oracle_mask: np.ndarray | None = None


def placement_rewards(placements, player_count):
    ranks = np.asarray(placements[:player_count], dtype=np.int64)
    if sorted(ranks.tolist()) != list(range(player_count)):
        raise ValueError('placements must be a permutation of 0..player_count-1')
    return (1 - 2 * ranks / (player_count - 1)).astype(np.float32)


def compute_gae(rewards, values, terminals, gamma=1.0, gae_lambda=0.95, bootstrap=0.0):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terminals = np.asarray(terminals, dtype=bool)
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != terminals.shape:
        raise ValueError('GAE arrays must be matching one-dimensional sequences')
    if not (np.isfinite(rewards).all() and np.isfinite(values).all() and math.isfinite(bootstrap)):
        raise ValueError('GAE inputs must be finite')
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError('invalid GAE discount')
    advantage = np.empty_like(rewards)
    tail = 0.0
    next_value = float(bootstrap)
    for i in range(len(rewards) - 1, -1, -1):
        continuation = 0.0 if terminals[i] else 1.0
        delta = rewards[i] + gamma * next_value * continuation - values[i]
        tail = delta + gamma * gae_lambda * continuation * tail
        advantage[i] = tail
        next_value = values[i]
    return advantage.astype(np.float32), (advantage + values).astype(np.float32)


def resolve_device(spec: str) -> torch.device:
    if spec == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(spec)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'requested CUDA device {spec!r} but CUDA is unavailable')
    return device


def _native_bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def resolve_amp_dtype(spec: str, device: torch.device) -> torch.dtype | None:
    if spec == 'none':
        return None
    if spec == 'auto':
        if device.type != 'cuda':
            return None
        return torch.bfloat16 if _native_bf16_supported() else torch.float16
    if spec == 'fp16':
        if device.type != 'cuda':
            raise ValueError('fp16 autocast requires a CUDA device')
        return torch.float16
    if spec == 'bf16':
        return torch.bfloat16
    raise ValueError(f'unsupported amp_dtype: {spec!r}')


def _to_device(tensor: torch.Tensor | None, device: torch.device, non_blocking: bool = False):
    if tensor is None or tensor.device == device:
        return tensor
    if non_blocking and device.type == 'cuda' and tensor.device.type == 'cpu':
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=non_blocking)


def _deterministic_uniform(seed: int, job_ids: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 mapping (seed, job_id, step) -> float32 in (0, 1)."""
    with np.errstate(over='ignore'):
        x = (np.uint64(seed) ^ np.uint64(0xA0761D6478BD642F))
        x = x + job_ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x = x + steps.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(40)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / (1 << 24))


class RolloutBuffer:
    """Contiguous preallocated rollout storage with list[Sample]-compatible sequence views.

    Eliminates per-decision Python Sample allocations and np.stack repacking while
    preserving seat-ordered indexing/slicing and mutation for tests and tooling.
    """

    def __init__(self, capacity: int = 4096, with_oracle: bool = False,
                 with_global_critic: bool = False, player_count: int = 4, encoder=None):
        cap = max(64, int(capacity))
        self.capacity = cap
        self.size = 0
        self.with_oracle = bool(with_oracle)
        self.with_global_critic = bool(with_global_critic)
        self.player_count = int(player_count)
        self._encoder = encoder
        self.frames = None
        if encoder is None:
            self.obs = np.empty((cap, 64, 34), dtype=np.float32)
            self.candidates = np.zeros((cap, MAX_CANDIDATES, CANDIDATE_DIM), dtype=np.float32)
            self.mask = np.zeros((cap, MAX_CANDIDATES), dtype=bool)
        else:
            self.frames = np.empty((cap, 96), dtype=np.int32)
        self.candidate_counts = np.empty((cap,), dtype=np.int64)
        self.context = np.empty((cap, 16), dtype=np.float32)
        self.style = np.empty((cap, 3), dtype=np.float32)
        self.actions = np.empty((cap,), dtype=np.int64)
        self.old_log_prob = np.empty((cap,), dtype=np.float32)
        self.old_value = np.empty((cap,), dtype=np.float32)
        self.reward = np.zeros((cap,), dtype=np.float32)
        self.terminal = np.zeros((cap,), dtype=bool)
        self.advantage = np.zeros((cap,), dtype=np.float32)
        self.target = np.zeros((cap,), dtype=np.float32)
        self.hand_number = np.zeros((cap,), dtype=np.int32)
        self.base_reward = np.zeros((cap,), dtype=np.float32)
        self.potential = np.zeros((cap,), dtype=np.float32)
        self.rank_reward = np.zeros((cap,), dtype=np.float32)
        self.style_reward = np.zeros((cap,), dtype=np.float32)
        self.oracle = np.zeros((cap, 16, 34), dtype=np.float32) if (with_oracle or with_global_critic) else None
        self.oracle_mask = np.zeros((cap, 16, 34), dtype=bool) if with_oracle else None
        self.seat_targets = np.zeros((cap, self.player_count), dtype=np.float32) if with_global_critic else None
        self._order: np.ndarray | None = None

    def __getattr__(self, name):
        # Preserve the original mutable CPU API for inspection or manual edits.
        # The hot update path decodes directly into GPU tensors instead.
        if name not in ('obs','candidates','mask') or self.__dict__.get('frames') is None:
            raise AttributeError(name)
        from .cuda_packed import decode_device
        encoder = self._encoder
        if not encoder.module.value:
            from .cuda_discard import CudaDiscard
            encoder = CudaDiscard(encoder.device)
        try:
            n = self.size
            # Debug access must not allocate the full rollout on the GPU.
            obs = np.empty((self.capacity, 64, 34), np.float32)
            cand = np.zeros((self.capacity, MAX_CANDIDATES, CANDIDATE_DIM), np.float32)
            mask = np.zeros((self.capacity, MAX_CANDIDATES), bool)
            for i in range(0, n, 16384):
                sl = slice(i, min(n,i+16384))
                x, a, _, m = decode_device(self.frames[sl], MAX_CANDIDATES, encoder)
                obs[sl],cand[sl],mask[sl] = x.cpu().numpy(),a.cpu().numpy(),m.cpu().numpy()
            self.obs, self.candidates, self.mask = obs, cand, mask
            self.frames = None
            return self.__dict__[name]
        finally:
            if encoder is not self._encoder:
                encoder.close()

    def _grow(self, needed: int):
        new_cap = max(needed, int(self.capacity * 1.5) + 1)
        n = self.size
        for name, zero_fill in (
            ('obs', False), ('candidates', True), ('mask', True),
            ('candidate_counts', False), ('context', False), ('style', False),
            ('actions', False), ('old_log_prob', False), ('old_value', False),
            ('reward', True), ('terminal', True), ('advantage', True), ('target', True),
            ('hand_number', True), ('base_reward', True), ('potential', True),
            ('rank_reward', True), ('style_reward', True),
        ):
            if self.frames is not None and name in ('obs','candidates','mask'):
                continue
            old = getattr(self, name)
            shape = (new_cap,) + old.shape[1:]
            arr = np.zeros(shape, dtype=old.dtype) if zero_fill else np.empty(shape, dtype=old.dtype)
            arr[:n] = old[:n]
            setattr(self, name, arr)
        if self.oracle is not None:
            arr = np.zeros((new_cap, 16, 34), dtype=np.float32)
            arr[:n] = self.oracle[:n]
            self.oracle = arr
        if self.oracle_mask is not None:
            arr = np.zeros((new_cap, 16, 34), dtype=bool)
            arr[:n] = self.oracle_mask[:n]
            self.oracle_mask = arr
        if self.seat_targets is not None:
            arr = np.zeros((new_cap, self.player_count), dtype=np.float32)
            arr[:n] = self.seat_targets[:n]
            self.seat_targets = arr
        if self.frames is not None:
            frames = np.empty((new_cap,96),np.int32)
            frames[:n] = self.frames[:n]
            self.frames = frames
        self.capacity = new_cap

    def reset(self):
        n = self.size
        if n > 0:
            if self.frames is None:
                self.candidates[:n].fill(0.0)
                self.mask[:n].fill(False)
            self.reward[:n].fill(0.0)
            self.terminal[:n].fill(False)
            self.advantage[:n].fill(0.0)
            self.target[:n].fill(0.0)
            self.hand_number[:n].fill(0)
            self.base_reward[:n].fill(0.0)
            self.potential[:n].fill(0.0)
            self.rank_reward[:n].fill(0.0)
            self.style_reward[:n].fill(0.0)
            if self.oracle is not None:
                self.oracle[:n].fill(0.0)
            if self.oracle_mask is not None:
                self.oracle_mask[:n].fill(False)
            if self.seat_targets is not None:
                self.seat_targets[:n].fill(0.0)
        self.size = 0
        self._order = None

    def reserve(self, count: int) -> int:
        start = self.size
        end = start + count
        if end > self.capacity:
            self._grow(end)
        self.size = end
        return start

    def finalize_order(self, order: np.ndarray):
        self._order = np.asarray(order, dtype=np.int64)

    def _phys(self, idx: int) -> int:
        n = len(self)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError('rollout index out of range')
        return int(self._order[idx]) if self._order is not None else idx

    def __len__(self) -> int:
        return len(self._order) if self._order is not None else self.size

    def _to_sample(self, phys: int, decoded=None) -> Sample:
        c = int(self.candidate_counts[phys])
        x, a = (self.obs[phys], self.candidates[phys]) if decoded is None else decoded
        return Sample(
            observation=x.copy(),
            candidates=a[:c].copy(),
            context=self.context[phys].copy(),
            style=self.style[phys].copy(),
            action=int(self.actions[phys]),
            old_log_prob=float(self.old_log_prob[phys]),
            old_value=float(self.old_value[phys]),
            reward=float(self.reward[phys]),
            terminal=bool(self.terminal[phys]),
            advantage=float(self.advantage[phys]),
            target=float(self.target[phys]),
            hand_number=int(self.hand_number[phys]),
            base_reward=float(self.base_reward[phys]),
            potential=float(self.potential[phys]),
            rank_reward=float(self.rank_reward[phys]),
            style_reward=float(self.style_reward[phys]),
            oracle=self.oracle[phys] if self.with_oracle else None,
            oracle_mask=self.oracle_mask[phys] if self.with_oracle else None,
        )

    def _read_samples(self, indices):
        if self.frames is None:
            for i in indices:
                yield self._to_sample(self._phys(i))
            return
        # A single sample inspection must not expand an entire multi-GB buffer.
        # Explicit mutations via __setitem__ still materialize the mutable arrays.
        from .cuda_packed import decode_device
        encoder = self._encoder
        if not encoder.module.value:
            from .cuda_discard import CudaDiscard
            encoder = CudaDiscard(encoder.device)
        try:
            for start in range(0, len(indices), 512):
                rows = [self._phys(i) for i in indices[start:start+512]]
                if self.frames is None:
                    for phys in rows:
                        yield self._to_sample(phys)
                    continue
                x, a, _, _ = decode_device(self.frames[rows], MAX_CANDIDATES, encoder)
                for phys, obs, choices in zip(rows, x.cpu().numpy(), a.cpu().numpy()):
                    decoded = (obs, choices) if self.frames is not None else None
                    yield self._to_sample(phys, decoded)
        finally:
            if encoder is not self._encoder:
                encoder.close()

    def __getitem__(self, item):
        if isinstance(item, slice):
            return list(self._read_samples(range(*item.indices(len(self)))))
        return next(self._read_samples([item]))

    def __setitem__(self, index: int, sample: Sample):
        phys = self._phys(index)
        c = len(sample.candidates)
        self.obs[phys] = sample.observation
        self.candidates[phys].fill(0.0)
        self.candidates[phys, :c] = sample.candidates
        self.mask[phys].fill(False)
        self.mask[phys, :c] = True
        self.candidate_counts[phys] = c
        self.context[phys] = sample.context
        self.style[phys] = sample.style
        self.actions[phys] = int(sample.action)
        self.old_log_prob[phys] = float(sample.old_log_prob)
        self.old_value[phys] = float(sample.old_value)
        self.reward[phys] = float(sample.reward)
        self.terminal[phys] = bool(sample.terminal)
        self.advantage[phys] = float(sample.advantage)
        self.target[phys] = float(sample.target)
        self.hand_number[phys] = int(sample.hand_number)
        self.base_reward[phys] = float(sample.base_reward)
        self.potential[phys] = float(sample.potential)
        self.rank_reward[phys] = float(sample.rank_reward)
        self.style_reward[phys] = float(sample.style_reward)
        if self.with_oracle and sample.oracle is not None:
            self.oracle[phys] = sample.oracle
            self.oracle_mask[phys] = sample.oracle_mask

    def __iter__(self):
        yield from self._read_samples(range(len(self)))

    def to_device_dict(self, device: torch.device):
        n = self.size
        if n == 0:
            raise ValueError('empty PPO rollout')
        width = int(self.candidate_counts[:n].max())
        # Avoid pin_memory() on multi-GB rollout arrays to prevent host RSS spikes and page-lock stalls.
        if not 1 <= width <= MAX_CANDIDATES:
            raise ValueError('invalid candidate width')
        if (self.frames is not None and device.type == 'cuda' and self._encoder.module.value
                and (device.index if device.index is not None else torch.cuda.current_device()) == self._encoder.device.index):
            from .cuda_packed import decode_device
            obs, candidates, _, mask = decode_device(self.frames[:n],width,self._encoder)
        else:
            obs = _to_device(torch.from_numpy(self.obs[:n]), device, non_blocking=False)
            candidates = _to_device(torch.from_numpy(np.ascontiguousarray(self.candidates[:n,:width])),device)
            mask = _to_device(torch.from_numpy(np.ascontiguousarray(self.mask[:n,:width])),device)
        oracle_dev = _to_device(torch.from_numpy(self.oracle[:n]), device, non_blocking=False) if self.oracle is not None else None
        out = {
            'oracle': oracle_dev if self.with_oracle else None,
            'oracle_mask': _to_device(torch.from_numpy(self.oracle_mask[:n]), device, non_blocking=False) if self.with_oracle else None,
            'critic_oracle': oracle_dev if self.with_global_critic else None,
            'seat_targets': _to_device(torch.from_numpy(self.seat_targets[:n]), device, non_blocking=False) if self.with_global_critic else None,
            'obs': obs,
            'style': _to_device(torch.from_numpy(self.style[:n]), device, non_blocking=False),
            'context': _to_device(torch.from_numpy(self.context[:n]), device, non_blocking=False),
            'candidates': candidates,
            'mask': mask,
            'actions': _to_device(torch.from_numpy(self.actions[:n]), device, non_blocking=False),
            'old_log_prob': _to_device(torch.from_numpy(self.old_log_prob[:n]), device, non_blocking=False),
            'old_value': _to_device(torch.from_numpy(self.old_value[:n]), device, non_blocking=False),
            'advantages': _to_device(torch.from_numpy(self.advantage[:n]), device, non_blocking=False),
            'targets': _to_device(torch.from_numpy(self.target[:n]), device, non_blocking=False),
            'candidate_counts': torch.from_numpy(self.candidate_counts[:n]),
        }
        if self._order is not None:
            out['_order'] = torch.from_numpy(self._order)
        return out


def pack_rollout(samples, device: torch.device = torch.device('cpu')):
    """Pack a rollout once into contiguous tensors resident on `device`."""
    if isinstance(samples, RolloutBuffer):
        return samples.to_device_dict(device)
    batch = tensor_batch(samples)
    counts = torch.tensor([len(s.candidates) for s in samples], dtype=torch.long)
    nb = device.type == 'cuda'
    packed = {key: _to_device(value, device, non_blocking=nb) for key, value in batch.items()}
    packed['candidate_counts'] = counts
    return packed


def slice_rollout(buffer, indices):
    """Zero-repack minibatch slice from a contiguous rollout buffer."""
    idx_cpu = indices if isinstance(indices, torch.Tensor) else torch.tensor(indices, dtype=torch.long)
    if '_order' in buffer:
        idx_cpu = buffer['_order'][idx_cpu]
    width = int(buffer['candidate_counts'][idx_cpu].max())
    device = buffer['obs'].device
    idx = idx_cpu.to(device, non_blocking=device.type == 'cuda') if idx_cpu.device != device else idx_cpu
    return {
        'oracle': buffer['oracle'][idx] if buffer['oracle'] is not None else None,
        'oracle_mask': buffer['oracle_mask'][idx] if buffer['oracle_mask'] is not None else None,
        'critic_oracle': buffer['critic_oracle'][idx] if buffer.get('critic_oracle') is not None else None,
        'seat_targets': buffer['seat_targets'][idx] if buffer.get('seat_targets') is not None else None,
        'obs': buffer['obs'][idx],
        'style': buffer['style'][idx],
        'context': buffer['context'][idx],
        'candidates': buffer['candidates'][idx, :width],
        'mask': buffer['mask'][idx, :width],
        'actions': buffer['actions'][idx],
        'old_log_prob': buffer['old_log_prob'][idx],
        'old_value': buffer['old_value'][idx],
        'advantages': buffer['advantages'][idx],
        'targets': buffer['targets'][idx],
    }


def tensor_batch(samples):
    if not samples:
        raise ValueError('empty PPO minibatch')
    width = max(len(s.candidates) for s in samples)
    candidates = np.zeros((len(samples), width, CANDIDATE_DIM), dtype=np.float32)
    masks = np.zeros((len(samples), width), dtype=bool)
    for i, sample in enumerate(samples):
        size = len(sample.candidates)
        if not 0 <= sample.action < size:
            raise ValueError('stored action is outside its original legal candidates')
        candidates[i, :size] = sample.candidates
        masks[i, :size] = True
    have_oracle = [s.oracle is not None for s in samples]
    if any(have_oracle) and not all(have_oracle):
        raise ValueError('mixed public and oracle samples')
    return {
        'oracle': torch.from_numpy(np.stack([s.oracle for s in samples])) if all(have_oracle) else None,
        'oracle_mask': torch.from_numpy(np.stack([s.oracle_mask for s in samples])) if all(have_oracle) else None,
        'obs': torch.from_numpy(np.stack([s.observation for s in samples])),
        'style': torch.from_numpy(np.stack([s.style for s in samples])),
        'context': torch.from_numpy(np.stack([s.context for s in samples])),
        'candidates': torch.from_numpy(candidates), 'mask': torch.from_numpy(masks),
        'actions': torch.tensor([s.action for s in samples], dtype=torch.long),
        'old_log_prob': torch.tensor([s.old_log_prob for s in samples]),
        'old_value': torch.tensor([s.old_value for s in samples]),
        'advantages': torch.tensor([s.advantage for s in samples]),
        'targets': torch.tensor([s.target for s in samples]),
    }


def clipped_policy_loss(new_log_prob, old_log_prob, advantages, clip_ratio):
    ratio = (new_log_prob - old_log_prob).exp()
    return -torch.minimum(ratio * advantages,
                          ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages).mean()


def style_update_weights(samples, balanced=False):
    """Update-local advantage normalization and equal total weight per observed z."""
    if isinstance(samples, RolloutBuffer):
        if samples._order is not None:
            order = samples._order
            advantages = samples.advantage[order].astype(np.float32, copy=False)
            styles = samples.style[order] if balanced else None
        else:
            n = samples.size
            advantages = samples.advantage[:n].astype(np.float32, copy=False)
            styles = samples.style[:n] if balanced else None
    else:
        advantages = np.array([s.advantage for s in samples], dtype=np.float32)
        styles = np.stack([s.style for s in samples]) if balanced else None
    normalized = np.empty_like(advantages)
    weights = np.ones(len(advantages), dtype=np.float32)
    if not balanced:
        return (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8), weights
    _, groups = np.unique(styles, axis=0, return_inverse=True)
    for group in np.unique(groups):
        indices = groups == group
        values = advantages[indices]
        normalized[indices] = (values - values.mean()) / max(float(values.std()), 1e-8)
        weights[indices] = len(advantages) / (len(np.unique(groups)) * indices.sum())
    return normalized, weights


class PPOTrainer:
    def __init__(self, config: PPOConfig, _grp_bundle=None):
        self.config = config
        torch.set_num_threads(config.torch_threads)
        torch.manual_seed(config.seed)
        self.device = resolve_device(config.device)
        if (config.cuda_lookahead or config.cuda_graph) and self.device.type != 'cuda':
            raise ValueError('CUDA collection requires a visible CUDA device')
        self._discard_encoder = None
        self._rollout_graphs = {}
        self._graph_visits = {}
        self._tail_graphs = 0
        self.graph_decisions = 0
        self._amp_dtype = resolve_amp_dtype(config.amp_dtype, self.device)
        self._scaler = torch.amp.GradScaler(
            'cuda', init_scale=4096.0,
            enabled=(self.device.type == 'cuda' and self._amp_dtype == torch.float16)
        )
        model_type = OracleGuidedPolicy if config.oracle_anneal_updates else PolicyNetwork
        extra = {"tile_head": True} if config.tile_head_lr else {}
        self.model = model_type(channels=config.channels, blocks=config.blocks, **extra).to(self.device)
        self.public_model.heads.fp32_projection = config.fp32_projection
        self._tensor_core = None
        self._update_graph = None
        if config.cuda_tensor_core:
            from .models.fast_conv import FixedStylePolicy
            self._tensor_core = FixedStylePolicy(self.public_model, config.style)
        self.global_critic = (
            GlobalCritic(channels=config.channels, blocks=max(2, config.blocks // 2),
                         player_count=3 if config.three_player else 4).to(self.device)
            if config.global_critic else None
        )
        self._compiled_backbone = (torch.compile(self.public_model.backbone)
                                   if config.compile_backbone else None)
        self._compiled_global_critic = (torch.compile(self.global_critic)
                                        if (config.compile_backbone and self.global_critic is not None) else None)
        self.grp_bundle = None
        self.grp_model = None
        if _grp_bundle is not None or config.grp_checkpoint is not None:
            self.grp_bundle, self.grp_model = load_grp_bundle(
                _grp_bundle if _grp_bundle is not None else config.grp_checkpoint,
                3 if config.three_player else 4)
        self._sampler = None
        self._rollout_buffer = None
        params = (list(self.model.parameters()) + list(self.global_critic.parameters())
                  if self.global_critic is not None else self.model.parameters())
        if config.tile_head_lr:
            tile_weight = self.public_model.tile_weight
            params = [{"params": [p for p in params if p is not tile_weight]},
                      {"params": [tile_weight], "lr": config.tile_head_lr}]
        self.optimizer = torch.optim.Adam(params, lr=config.learning_rate,
                                          fused=True if config.cuda_tensor_core else None,
                                          capturable=config.cuda_update_graph)
        self.updates = 0
        self.matches = 0
        self.decisions = 0
        self.last_summaries = []
        self._rollout_pending = False

    @property
    def public_model(self):
        return self.model.actor if isinstance(self.model, OracleGuidedPolicy) else self.model

    def close(self):
        self._update_graph = None
        self._rollout_graphs.clear()
        if self._tensor_core is not None:
            self._tensor_core.close()
        self._graph_visits.clear()
        self._tail_graphs = 0
        if self._discard_encoder is not None:
            self._discard_encoder.close()
            self._discard_encoder = None
        if self._sampler is not None:
            self._sampler.close()
            self._sampler = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def collect(self, opponents=None):
        """Synchronous on-policy batch; worker errors discard the whole batch."""
        if self._rollout_pending:
            raise RuntimeError('finish the pending PPO update before collecting again')
        self._rollout_pending = True
        try:
            return self._collect(opponents)
        except BaseException:
            self.close()
            self._rollout_pending = False
            raise

    def _collect(self, opponents=None):
        cfg = self.config
        self.model.eval()
        if self._tensor_core is not None:
            self._tensor_core.refresh()
        if self.global_critic is not None:
            self.global_critic.eval()
        if opponents is not None and not opponents:
            raise ValueError('opponent pool must be nonempty')
        count = 3 if cfg.three_player else 4
        jobs = [{'job_id': index, 'seed': hand_seed(cfg.seed, index), 'dealer': index % count}
                for index in range(self.matches, self.matches+cfg.matches_per_update)]
        if opponents is not None:
            for job in jobs:
                job['learner_seat'] = job['job_id'] % count
                job['dealer'] = (job['job_id'] // count) % count
        job_style_tuples = {j['job_id']: (tuple(STYLE_PRESETS.values())[j['job_id'] % 3]
                                          if cfg.style_sampling == 'balanced' else tuple(cfg.style))
                            for j in jobs}
        job_styles = {jid: np.asarray(z, dtype=np.float32) for jid, z in job_style_tuples.items()}
        per_job = {j['job_id']: [[] for _ in range(count)] for j in jobs}
        job_steps = {j['job_id']: 0 for j in jobs}
        generators = ({j['job_id']: torch.Generator().manual_seed(
            hand_seed(cfg.seed ^ 0xA0761D6478BD642F, j['job_id']) % (1 << 63)) for j in jobs}
            if (opponents is not None or (isinstance(self.model, OracleGuidedPolicy) and
                                          oracle_keep_probability(self.updates, cfg.oracle_anneal_updates) > 0))
            else None)
        guided = isinstance(self.model, OracleGuidedPolicy)
        use_gc = self.global_critic is not None
        keep = oracle_keep_probability(self.updates, cfg.oracle_anneal_updates)
        deferred = cfg.cuda_lookahead and opponents is None
        if deferred and self._discard_encoder is None:
            from .cuda_discard import CudaDiscard
            self._discard_encoder = CudaDiscard(self.device, threads=448)
        compact = deferred and cfg.cuda_table_threads > 0
        est_cap = max(4096, len(jobs) * (1150 if opponents is None else 320))
        if (self._rollout_buffer is None or self._rollout_buffer.with_oracle != guided or
                (self._rollout_buffer.frames is not None) != compact or
                (compact and self._rollout_buffer._encoder is not self._discard_encoder) or
                self._rollout_buffer.with_global_critic != use_gc or
                self._rollout_buffer.player_count != count):
            self._rollout_buffer = RolloutBuffer(capacity=est_cap, with_oracle=guided,
                                                 with_global_critic=use_gc, player_count=count,
                                                 encoder=self._discard_encoder if compact else None)
        else:
            self._rollout_buffer.reset()
        buf = self._rollout_buffer
        # External CPU opponents must always receive complete public observations.
        encoded = []
        self.graph_decisions = 0
        full_batch = min(len(jobs), cfg.num_workers * cfg.envs_per_worker) if cfg.num_workers else 1

        def learner_infer(requests):
            n = len(requests)
            start = buf.reserve(n)
            end = start + n
            max_w = 0
            req_job_ids = np.empty(n, dtype=np.int64)
            req_steps = np.empty(n, dtype=np.int64)
            for i, request in enumerate(requests):
                idx = start + i
                c = len(request.candidates)
                if c > max_w:
                    max_w = c
                buf.obs[idx] = request.observation
                buf.candidates[idx, :c] = request.candidates
                buf.mask[idx, :c] = True
                buf.candidate_counts[idx] = c
                buf.context[idx] = request.context
                buf.style[idx] = job_styles[request.job_id]
                buf.hand_number[idx] = request.hand_number
                jid = request.job_id
                step_no = job_steps[jid]
                job_steps[jid] = step_no + 1
                req_job_ids[i] = jid
                req_steps[i] = step_no
                if guided:
                    if keep > 0:
                        if request.oracle is None:
                            raise RuntimeError('training oracle input is missing')
                        buf.oracle[idx] = request.oracle
                        buf.oracle_mask[idx] = (torch.rand((16, 34), generator=generators[jid]) < keep).numpy()
                    else:
                        buf.oracle[idx].fill(0.0)
                        buf.oracle_mask[idx].fill(False)
                elif use_gc:
                    if request.oracle is None:
                        raise RuntimeError('global critic privileged input is missing')
                    buf.oracle[idx] = request.oracle
                per_job[jid][request.seat].append(idx)

            return infer_rows(start, end, max_w, req_job_ids, req_steps)

        def native_infer(n, width, obs, context, candidates, meta):
            start = buf.reserve(n)
            end = start + n
            ids, seats, steps, hands, sizes = meta[:n].T
            buf.obs[start:end] = obs[:n]
            buf.context[start:end] = context[:n]
            buf.candidates[start:end, :width] = candidates[:n, :width]
            buf.candidate_counts[start:end] = sizes
            buf.hand_number[start:end] = hands
            buf.mask[start:end, :width] = np.arange(width) < sizes[:, None]
            if cfg.style_sampling == 'fixed':
                buf.style[start:end] = cfg.style
            else:
                buf.style[start:end] = np.asarray(list(STYLE_PRESETS.values()), dtype=np.float32)[ids % 3]
            for idx, (jid, seat) in enumerate(zip(ids.tolist(), seats.tolist()), start):
                per_job[jid][seat].append(idx)
            return infer_rows(start, end, width, ids, steps)

        def infer_rows(start, end, max_w, req_job_ids, req_steps):
            n = end - start
            u = _deterministic_uniform(cfg.seed, req_job_ids, req_steps)
            if cfg.cuda_graph and opponents is None:
                if self._tensor_core is not None:
                    # The tensor-core kernel has identical accumulation order for
                    # all rows; all unused candidate slots are masked to -inf.
                    rows = min(full_batch, max(8, 1 << (n-1).bit_length()))
                    width = 16 if max_w<=16 else 32 if max_w<=32 else 48
                    key = (rows, width)
                    if key not in self._rollout_graphs:
                        from .cuda_rollout import RolloutGraph
                        self._rollout_graphs[key] = RolloutGraph(self.public_model,self._discard_encoder,
                            rows,width,None,self.device,plan=self._tensor_core)
                else:
                    key = (n, max_w)
                if key not in self._rollout_graphs:
                    full = n == full_batch
                    capture = full and len(self._rollout_graphs) - self._tail_graphs < 8
                    if not full and self._tail_graphs < cfg.cuda_tail_graphs:
                        # Cold shapes use eager inference. Amortize graph creation
                        # only over repeated tails, without padding candidate rows.
                        self._graph_visits[key] = self._graph_visits.get(key, 0) + 1
                        capture = self._graph_visits[key] >= 8
                    if capture:
                        from .cuda_rollout import RolloutGraph
                        self._rollout_graphs[key] = RolloutGraph(self.public_model, self._discard_encoder,
                                                                n, max_w, self._amp_dtype, self.device)
                        self._tail_graphs += int(not full)
                if key in self._rollout_graphs:
                    self.graph_decisions += n
                    return self._rollout_graphs[key].run(buf, start, end, u, encoded)
            nb = self.device.type == 'cuda'
            oracle_t = (_to_device(torch.from_numpy(buf.oracle[start:end]), self.device, non_blocking=nb)
                        if (guided or use_gc) else None)
            infer_batch = {
                'oracle': oracle_t if guided else None,
                'oracle_mask': _to_device(torch.from_numpy(buf.oracle_mask[start:end]), self.device, non_blocking=nb) if guided else None,
                'critic_oracle': oracle_t if use_gc else None,
                'obs': _to_device(torch.from_numpy(buf.obs[start:end]), self.device, non_blocking=nb),
                'style': _to_device(torch.from_numpy(buf.style[start:end]), self.device, non_blocking=nb),
                'context': _to_device(torch.from_numpy(buf.context[start:end]), self.device, non_blocking=nb),
                'candidates': _to_device(torch.from_numpy(np.ascontiguousarray(buf.candidates[start:end, :max_w])), self.device, non_blocking=nb),
                'mask': _to_device(torch.from_numpy(np.ascontiguousarray(buf.mask[start:end, :max_w])), self.device, non_blocking=nb),
            }
            with torch.inference_mode():
                if deferred:
                    self._discard_encoder.encode_(infer_batch['obs'])
                    # These channels are binary after encoding. Defer the return
                    # copy until the entire rollout has finished collecting.
                    encoded.append(infer_batch['obs'][:,48:].to(torch.uint8))
                with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype,
                                        enabled=self._amp_dtype is not None):
                    output = self._forward_batch(infer_batch, use_compiled=False, compute_value=not use_gc)
                    if use_gc:
                        values = self.global_critic(infer_batch['obs'], infer_batch['critic_oracle'],
                                                    infer_batch['context'])[:, 0].float()
                    else:
                        values = output['value'].float()
                logits = output['candidate_logits'].float()
                probs = torch.softmax(logits, dim=-1)
                cdf = probs.cumsum(dim=-1)
                u_t = _to_device(torch.from_numpy(u), self.device, non_blocking=nb)
                counts_t = _to_device(torch.from_numpy(buf.candidate_counts[start:end]), self.device, non_blocking=nb)
                actions_t = (cdf < u_t.unsqueeze(-1)).sum(dim=-1).clamp(max=counts_t - 1)
                logs_t = torch.log_softmax(logits, dim=-1).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)
                actions_np = actions_t.cpu().numpy()
                logs_np = logs_t.cpu().numpy()
                values_np = values.cpu().numpy()
            buf.actions[start:end] = actions_np
            buf.old_log_prob[start:end] = logs_np
            buf.old_value[start:end] = values_np
            return actions_np.tolist()

        def infer(requests):
            if opponents is None:
                return learner_infer(requests)
            actions = [None]*len(requests)
            learner_indices = [i for i,r in enumerate(requests) if r.seat == r.job_id % count]
            if learner_indices:
                selected = learner_infer([requests[i] for i in learner_indices])
                for i,action in zip(learner_indices,selected):
                    actions[i] = action
            for i,request in enumerate(requests):
                if actions[i] is None:
                    policy = opponents[(request.job_id+request.seat) % len(opponents)]
                    actions[i] = policy.choose(request,generators[request.job_id])
            return actions

        options = {'three_player': cfg.three_player, 'lookahead': cfg.lookahead,
                   'max_hands': cfg.max_hands, 'oracle': (guided and keep > 0) or use_gc,
                   'compute_analysis': opponents is not None, 'defer_lookahead': deferred}
        if cfg.cuda_tables and opponents is None:
            # Single C++ producer, preserving the same logical lane layout as
            # MultiprocessSampler. No worker processes or hidden observations.
            workers = min(max(1, cfg.num_workers), len(jobs))
            slots = min(cfg.envs_per_worker, math.ceil(len(jobs) / workers)) if cfg.num_workers else 1
            if compact:
                from .cuda_packed import collect
                results = collect(self, buf, jobs, workers, slots, per_job)
            else:
                results = core.collect_cuda_tables(jobs, workers, slots, cfg.max_hands, native_infer)
        elif cfg.num_workers:
            if self._sampler is None:
                workers = min(cfg.num_workers, len(jobs))
                envs_per_worker = max(1, min(cfg.envs_per_worker, math.ceil(len(jobs) / workers)))
                self._sampler = MultiprocessSampler(workers, cfg.worker_timeout, envs_per_worker=envs_per_worker)
            results = self._sampler.sample(jobs, infer, options)
        else:
            results = sample_serial(jobs, infer, options)
        if encoded:
            # Physical allocation order, before seat/episode reordering for GAE.
            buf.obs[:buf.size,48:] = torch.cat(encoded,dim=0).cpu().numpy()
            encoded.clear()
        summaries = []
        order_parts = []
        for job in jobs:
            summary = results[job['job_id']]
            rewards = placement_rewards(summary['settlement']['placements'], count)
            summary['terminal_rewards'] = rewards.tolist()
            summary['oracle_keep_probability'] = keep
            summary['learner_seat'] = job.get('learner_seat')
            summary['opponent_pool'] = [p.name for p in opponents] if opponents is not None else None
            summary['style_reward_scale'] = cfg.style_reward_scale
            summary['learner_style'] = list(job_style_tuples[job['job_id']])
            summary['style_sampling'] = cfg.style_sampling
            summary['seat_decisions'] = [len(t) for t in per_job[job['job_id']]]
            summaries.append(summary)
            predictions = None
            if self.grp_model is not None:
                with torch.inference_mode():
                    predictions = self.grp_model(torch.from_numpy(round_features(summary))).numpy()
            for seat, idx_list in enumerate(per_job[job['job_id']]):
                if not len(idx_list):
                    continue
                idxs = np.asarray(idx_list, dtype=np.int64)
                order_parts.append(idxs)
                buf.rank_reward[idxs[-1]] = float(rewards[seat])
                buf.terminal[idxs[-1]] = True
                if cfg.style_reward_scale > 0:
                    hand_rewards = style_hand_rewards(summary, seat, job_styles[job['job_id']], cfg.style_reward_scale)
                    hnums = buf.hand_number[idxs]
                    assigned = np.zeros(len(idxs), dtype=np.float32)
                    unassigned = 0.0
                    for hand, hrew in enumerate(hand_rewards):
                        pos = int(np.searchsorted(hnums, hand, side='right')) - 1
                        if pos >= 0:
                            assigned[pos] += hrew
                        else:
                            unassigned += float(hrew)
                    summary.setdefault('unassigned_style_rewards', {})[str(seat)] = unassigned
                    buf.style_reward[idxs] = assigned
                    buf.base_reward[idxs] = buf.rank_reward[idxs] + assigned
                else:
                    summary.setdefault('unassigned_style_rewards', {})[str(seat)] = 0.0
                    buf.base_reward[idxs] = buf.rank_reward[idxs]
                if predictions is not None:
                    hnums = buf.hand_number[idxs]
                    pots = np.where(hnums > 0, cfg.grp_scale * predictions[seat, np.maximum(hnums - 1, 0)], 0.0).astype(np.float32)
                    buf.potential[idxs] = pots
                    shaped = potential_rewards(buf.base_reward[idxs], pots, cfg.gamma)
                    buf.reward[idxs] = shaped
                else:
                    buf.reward[idxs] = buf.base_reward[idxs]
                if not (cfg.cuda_tables and deferred):
                    advantages, targets = compute_gae(
                        buf.reward[idxs], buf.old_value[idxs], buf.terminal[idxs],
                        cfg.gamma, cfg.gae_lambda,
                    )
                    buf.advantage[idxs] = advantages
                    buf.target[idxs] = targets
                if use_gc:
                    rel_rewards = np.array([rewards[(seat + rel) % count] for rel in range(count)], dtype=np.float32)
                    buf.seat_targets[idxs] = rel_rewards
        if buf.size == 0:
            raise RuntimeError('no trainable policy decisions were collected')
        order = np.concatenate(order_parts)
        if cfg.cuda_tables and deferred:
            buf.advantage[:buf.size], buf.target[:buf.size] = self._discard_encoder.seat_gae(
                buf.reward[:buf.size], buf.old_value[:buf.size], order,
                [len(part) for part in order_parts], cfg.gamma, cfg.gae_lambda)
        buf.finalize_order(order)
        self.matches += len(jobs)
        self.decisions += buf.size
        self.last_summaries = summaries
        return buf, summaries

    def _forward_batch(self, batch, use_compiled: bool = False, compute_value: bool = True):
        if self._tensor_core is not None:
            return self._tensor_core(batch['obs'],batch['candidates'],batch['mask'],batch['context'],
                                     compute_value=compute_value)
        if use_compiled and self._compiled_backbone is not None:
            features = self._compiled_backbone(batch['obs'], batch['style'])
            if isinstance(self.model, OracleGuidedPolicy):
                oracle, oracle_mask = batch['oracle'], batch['oracle_mask']
                if oracle is not None:
                    if oracle.shape != (batch['obs'].shape[0], 16, 34) or oracle_mask is None or \
                            oracle_mask.shape != oracle.shape or oracle_mask.dtype != torch.bool:
                        raise ValueError('oracle and saved bool mask must have shape [B,16,34]')
                    features = features + self.model.adapter(oracle.masked_fill(~oracle_mask, 0.0))
                elif oracle_mask is not None:
                    raise ValueError('mask supplied without oracle')
                return self.model.actor.heads(features, batch['candidates'], batch['mask'],
                                              batch['context'], compute_aux=False, compute_value=compute_value)
            if batch['oracle'] is not None:
                raise ValueError('public policy cannot consume oracle samples')
            return self.model.heads(features, batch['candidates'], batch['mask'],
                                    batch['context'], compute_aux=False, compute_value=compute_value)
        args = (batch['obs'], batch['style'], batch['candidates'], batch['mask'], batch['context'])
        if isinstance(self.model, OracleGuidedPolicy):
            return self.model(*args, oracle=batch['oracle'], oracle_mask=batch['oracle_mask'],
                              compute_aux=False, compute_value=compute_value)
        if batch['oracle'] is not None:
            raise ValueError('public policy cannot consume oracle samples')
        return self.model(*args, compute_aux=False, compute_value=compute_value)

    def update(self, samples):
        cfg = self.config
        if not self._rollout_pending:
            raise RuntimeError('no pending on-policy rollout')
        if self._tensor_core is not None:
            if not isinstance(samples, RolloutBuffer):
                raise TypeError('tensor-core PPO requires a native RolloutBuffer')
            # Verify against the *current* weights, including edits after collection.
            self._tensor_core.refresh()
            style = np.asarray(cfg.style, dtype=np.float32)
            if not np.all(samples.style[:samples.size] == style):
                raise ValueError('fixed-style rollout contains a different style')
        encoder = None
        if cfg.cuda_update_graph and samples.frames is not None:
            from .cuda_packed import compact_rollout
            encoder = self._discard_encoder
            buffer = compact_rollout(samples, encoder)
        else:
            buffer = pack_rollout(samples, device=self.device)
        # Exact saved candidate sets, style and public context must reproduce
        # behavior probabilities BEFORE the first parameter update.
        drift = 0.0
        if cfg.cuda_update_graph:
            from .cuda_update import UpdateGraph
            width = max(24, int(samples.candidate_counts[:samples.size].max()))
            if (self._update_graph is None or self._update_graph.width < width
                    or self._update_graph.encoder is not encoder):
                with torch.cuda.device(self.device):
                    self._update_graph = UpdateGraph(self._tensor_core, self.optimizer, cfg, width, encoder)
        if cfg.verify_behavior_prob and self._update_graph is not None:
            self.model.eval()
            with torch.cuda.device(self.device):
                drift = self._update_graph.verify(buffer)
            if not math.isfinite(drift) or drift > 1e-4:
                raise RuntimeError(f'behavior log-prob mismatch: {drift}; refusing off-policy update')
        elif cfg.verify_behavior_prob:
            self.model.eval()
            with torch.inference_mode():
                for start in range(0, len(samples), cfg.minibatch_size):
                    idx = torch.arange(start, min(start + cfg.minibatch_size, len(samples)), dtype=torch.long)
                    batch = slice_rollout(buffer, idx)
                    with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype,
                                            enabled=self._amp_dtype is not None):
                        out = self._forward_batch(batch, use_compiled=False, compute_value=False)
                    log_prob = Categorical(logits=out['candidate_logits'].float()).log_prob(batch['actions'])
                    error = float((log_prob - batch['old_log_prob']).abs().max())
                    if not math.isfinite(error):
                        raise RuntimeError('non-finite behavior log-prob; refusing off-policy update')
                    drift = max(drift, error)
            if not math.isfinite(drift) or drift > 1e-4:
                raise RuntimeError(f'behavior log-prob mismatch: {drift}; refusing off-policy update')
        balanced=cfg.style_sampling=='balanced'
        normalized,style_weights=style_update_weights(samples,balanced)
        normalized_t = _to_device(torch.from_numpy(normalized), self.device, non_blocking=self.device.type == 'cuda')
        style_weights_t = _to_device(torch.from_numpy(style_weights), self.device, non_blocking=self.device.type == 'cuda')
        # Keep raw advantages in the saved rollout; normalization is update-local.
        self.model.train()
        use_gc = self.global_critic is not None
        if use_gc:
            self.global_critic.train()
        all_params = (list(self.model.parameters()) + list(self.global_critic.parameters())
                      if use_gc else list(self.model.parameters()))
        if self._update_graph is not None:
            with torch.cuda.device(self.device):
                metrics, stopped = self._update_graph.train(buffer, normalized_t)
            return self._finish_update(samples, metrics, all_params, style_weights, drift, stopped)
        metrics = []
        stopped = False
        for epoch in range(cfg.epochs):
            order = torch.randperm(len(samples))
            for start in range(0, len(samples), cfg.minibatch_size):
                idx_cpu = order[start:start + cfg.minibatch_size]
                batch = slice_rollout(buffer, idx_cpu)
                idx_dev = idx_cpu.to(self.device, non_blocking=self.device.type == 'cuda') if self.device.type != 'cpu' else idx_cpu
                is_full_mb = len(idx_cpu) == cfg.minibatch_size
                with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype,
                                        enabled=self._amp_dtype is not None):
                    out = self._forward_batch(batch, use_compiled=is_full_mb, compute_value=not use_gc)
                    if use_gc:
                        critic_fn = (self._compiled_global_critic
                                     if (is_full_mb and self._compiled_global_critic is not None)
                                     else self.global_critic)
                        pred_all = critic_fn(batch['obs'], batch['critic_oracle'], batch['context']).float()
                logits = out['candidate_logits'].float()
                log_probs_all = torch.log_softmax(logits, dim=-1)
                log_prob = log_probs_all.gather(1, batch['actions'].unsqueeze(-1)).squeeze(-1)
                log_ratio = log_prob - batch['old_log_prob']
                ratio = log_ratio.exp()
                kl_items = (ratio - 1) - log_ratio
                weights = style_weights_t[idx_dev]
                approx_kl = (weights * kl_items).mean() if balanced else kl_items.mean()
                stop_kl = approx_kl
                if balanced:
                    # A well-behaved style must not hide excessive drift in another.
                    _, groups = torch.unique(batch['style'], dim=0, return_inverse=True)
                    stop_kl = torch.stack([kl_items[groups == g].mean() for g in torch.unique(groups)]).max()
                if not torch.isfinite(approx_kl):
                    raise RuntimeError('non-finite PPO probability ratio')
                if float(stop_kl.detach()) > 1.5 * cfg.target_kl:
                    stopped = True
                    break
                advantage = normalized_t[idx_dev]
                if balanced:
                    policy_loss = -(weights * torch.minimum(ratio * advantage, ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * advantage)).mean()
                else:
                    policy_loss = clipped_policy_loss(log_prob, batch['old_log_prob'], advantage, cfg.clip_ratio)
                if use_gc:
                    seat_err = (pred_all - batch['seat_targets']).square()
                    value_items = seat_err.mean(dim=-1)
                    value_loss = 0.5 * ((weights * value_items).mean() if balanced else value_items.mean())
                    critic_mse_self = (pred_all[:, 0] - batch['targets']).square().mean()
                    critic_mse_all = seat_err.mean()
                else:
                    values_pred = out['value'].float()
                    clipped_value = batch['old_value'] + (values_pred - batch['old_value']).clamp(-cfg.clip_ratio, cfg.clip_ratio)
                    value_items = torch.maximum((values_pred - batch['targets']).square(), (clipped_value - batch['targets']).square())
                    value_loss = .5 * ((weights * value_items).mean() if balanced else value_items.mean())
                    critic_mse_self = (values_pred - batch['targets']).square().mean()
                    critic_mse_all = critic_mse_self
                entropy_items = -(log_probs_all.exp() * log_probs_all.masked_fill(~batch['mask'], 0.0)).sum(dim=-1)
                entropy = (weights * entropy_items).mean() if balanced else entropy_items.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError('non-finite PPO objective')
                self.optimizer.zero_grad(set_to_none=True)
                if self._scaler.is_enabled():
                    self._scaler.scale(loss).backward()
                    self._scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm,
                                                              error_if_nonfinite=False)
                    self._scaler.step(self.optimizer)
                    self._scaler.update()
                else:
                    if self._tensor_core is not None:
                        (loss * 128.).backward()
                        torch._foreach_mul_([p.grad for p in all_params if p.grad is not None], 1./128.)
                    else:
                        loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm,
                                                              error_if_nonfinite=True)
                    self.optimizer.step()
                metrics.append({'loss': float(loss.detach()), 'policy_loss': float(policy_loss.detach()),
                                'value_loss': float(value_loss.detach()),
                                'critic_mse_self': float(critic_mse_self.detach()),
                                'critic_mse_all': float(critic_mse_all.detach()),
                                'entropy': float(entropy.detach()),
                                'approx_kl': float(approx_kl.detach()),
                                'clip_fraction': float(((ratio - 1).abs() > cfg.clip_ratio).float().mean().detach()),
                                'grad_norm': float(grad_norm), 'size': len(idx_cpu)})
            if stopped:
                break
        return self._finish_update(samples, metrics, all_params, style_weights, drift, stopped)

    def _finish_update(self, samples, metrics, all_params, style_weights, drift, stopped):
        cfg = self.config
        if not metrics:
            raise RuntimeError('PPO stopped without an optimizer step')
        if not all(torch.isfinite(p).all() for p in all_params):
            raise RuntimeError('PPO produced non-finite parameters')
        self.updates += 1
        self._rollout_pending = False
        weight = sum(m['size'] for m in metrics)
        result = {key: sum(m[key] * m['size'] for m in metrics) / weight
                  for key in metrics[0] if key != 'size'}
        result.update({'update': self.updates, 'matches_total': self.matches,
                       'decisions_total': self.decisions, 'rollout_decisions': len(samples),
                       'optimizer_steps': len(metrics), 'early_stop_kl': stopped,
                       'behavior_log_prob_max_error': drift,
                       'oracle_keep_probability': oracle_keep_probability(self.updates-1, cfg.oracle_anneal_updates)})
        styles = samples.style[:samples.size] if isinstance(samples, RolloutBuffer) else np.stack([s.style for s in samples])
        fixed = self._tensor_core is not None or (cfg.style_sampling == 'fixed' and np.all(styles == styles[0]))
        result['style_groups'] = 1 if fixed else int(len(np.unique(styles,axis=0)))
        result['style_weight_min']=float(style_weights.min())
        result['style_weight_max']=float(style_weights.max())
        for role,z in STYLE_PRESETS.items():
            expected = np.asarray(z,dtype=np.float32)
            if fixed:
                result[f'style_samples_{role}'] = len(styles) if np.array_equal(styles[0], expected) else 0
            else:
                result[f'style_samples_{role}'] = int((styles==expected).all(1).sum())
        return result

    def train_update(self, opponents=None):
        samples, summaries = self.collect(opponents)
        return self.update(samples), summaries

    def save_checkpoint(self, path):
        """Update-boundary checkpoint; no partially collected match is serialized."""
        if self._rollout_pending:
            raise RuntimeError('checkpoint requires a successfully completed PPO update')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = self.checkpoint_state()
        temporary = path.with_name(path.name + '.tmp')
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

    def checkpoint_state(self, rng_state=None):
        if self._rollout_pending:
            raise RuntimeError('checkpoint requires a successfully completed PPO update')
        model_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        gc_state = ({k: v.detach().cpu() for k, v in self.global_critic.state_dict().items()}
                    if self.global_critic is not None else None)
        return {'version': CHECKPOINT_VERSION, 'observation_version': core.OBSERVATION_VERSION,
                      'match_context_version': MATCH_CONTEXT_VERSION, 'config': asdict(self.config),
                      'model': model_state, 'global_critic': gc_state,
                      'optimizer': self.optimizer.state_dict(),
                      'updates': self.updates, 'matches': self.matches, 'decisions': self.decisions,
                      'torch_rng': torch.get_rng_state() if rng_state is None else rng_state, 'last_summaries': self.last_summaries,
                      'grp_bundle': self.grp_bundle, 'oracle_version': 1, 'style_reward_version': STYLE_REWARD_VERSION}

    @classmethod
    def load_checkpoint(cls, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        return cls.from_checkpoint_state(checkpoint)

    @classmethod
    def from_checkpoint_state(cls, checkpoint):
        if (checkpoint['version'] not in (1, 2, 3, CHECKPOINT_VERSION) or
            checkpoint['observation_version'] != core.OBSERVATION_VERSION or
            checkpoint['match_context_version'] != MATCH_CONTEXT_VERSION):
            raise ValueError('incompatible checkpoint/observation/context version')
        if checkpoint['version'] >= 2 and checkpoint.get('oracle_version') != 1:
            raise ValueError('incompatible oracle feature version')
        if checkpoint['version'] >= 3 and checkpoint.get('style_reward_version') != STYLE_REWARD_VERSION:
            raise ValueError('incompatible style reward version')
        trainer = cls(PPOConfig(**checkpoint['config']), _grp_bundle=checkpoint.get('grp_bundle'))
        trainer.model.load_state_dict(checkpoint['model'], strict=True)
        if trainer.global_critic is not None:
            if checkpoint.get('global_critic') is None:
                raise ValueError('checkpoint missing global_critic state')
            trainer.global_critic.load_state_dict(checkpoint['global_critic'], strict=True)
        trainer.optimizer.load_state_dict(checkpoint['optimizer'])
        trainer.updates = checkpoint['updates']
        trainer.matches = checkpoint['matches']
        trainer.decisions = checkpoint['decisions']
        trainer.last_summaries = checkpoint['last_summaries']
        torch.set_rng_state(checkpoint['torch_rng'])
        return trainer
