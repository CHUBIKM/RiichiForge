"""Public round-end histories and terminal-anchored potential shaping."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .models.grp import GRP_FEATURE_VERSION, GlobalRewardPredictor

GRP_CHECKPOINT_VERSION = 1


def round_features(summary):
    n = summary['player_count']
    hands = summary['hand_results']
    if n not in (3, 4) or not hands:
        raise ValueError('GRP requires a complete three/four-player match')
    features = np.zeros((n, len(hands), 18), dtype=np.float32)
    initial = summary['initial_dealer']
    for k, hand in enumerate(hands):
        points = hand['points']
        if len(points) != n:
            raise ValueError('missing public round-end scores')
        order = sorted(range(n), key=lambda s: (-points[s], (s-initial) % n))
        ranks = {seat: rank for rank, seat in enumerate(order)}
        for seat in range(n):
            relative = [(seat+i) % n for i in range(n)]
            features[seat, k, :n] = [points[i]/50000 for i in relative]
            features[seat, k, 4:4+n] = [hand['point_deltas'][i]/10000 for i in relative]
            features[seat, k, 8:8+n] = [ranks[i]/(n-1) for i in relative]
            features[seat, k, 12:] = [hand['round_index']/3, hand['hand_index']/3,
                                     hand['honba']/10, hand['riichi_sticks']/10,
                                     ((hand['dealer']-seat) % n)/3, n/4]
    if not np.isfinite(features).all():
        raise ValueError('non-finite GRP features')
    return features


def potential_rewards(base_rewards, potentials, gamma=1.0):
    """One seat's complete decision trajectory; terminal Phi is exactly zero."""
    rewards = np.asarray(base_rewards, dtype=np.float64)
    phi = np.asarray(potentials, dtype=np.float64)
    if rewards.ndim != 1 or rewards.shape != phi.shape or not 0 <= gamma <= 1:
        raise ValueError('invalid potential sequence')
    if not np.isfinite(rewards).all() or not np.isfinite(phi).all():
        raise ValueError('non-finite potential sequence')
    next_phi = np.concatenate((phi[1:], [0.0])) if len(phi) else phi
    return (rewards + gamma*next_phi - phi).astype(np.float32)


def make_record(summary, source='self_play'):
    features = round_features(summary)
    n = summary['player_count']
    ranks = summary['settlement']['placements'][:n]
    if sorted(ranks) != list(range(n)):
        raise ValueError('invalid final placements')
    group = str(summary['seed'])
    return {'version': 1, 'feature_version': GRP_FEATURE_VERSION,
            'match_id': f'{n}:{group}:{summary["initial_dealer"]}', 'split_group': group,
            'source': source, 'player_count': n, 'summary': summary,
            'features': features.tolist(), 'targets': [1-2*r/(n-1) for r in ranks]}


def read_records(path):
    records, seen = [], set()
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if record.get('source') not in ('self_play', 'licensed_log'):
            raise ValueError('dataset must declare its actual source')
        if record.get('version') != 1 or record.get('feature_version') != GRP_FEATURE_VERSION:
            raise ValueError('incompatible GRP data version')
        verified = make_record(record['summary'], record['source'])
        for field in ('match_id', 'split_group', 'player_count', 'features', 'targets'):
            if record[field] != verified[field]:
                raise ValueError(f'GRP record does not match public match data: {field}')
        if record['match_id'] in seen:
            raise ValueError('duplicate GRP match')
        seen.add(record['match_id'])
        records.append(record)
    if not records:
        raise ValueError('empty GRP dataset')
    return records


def split_records(records, validation_fraction=.25, seed=0):
    if not 0 < validation_fraction < 1:
        raise ValueError('validation fraction must be between zero and one')
    groups = sorted({r['split_group'] for r in records})
    if len(groups) < 2:
        raise ValueError('at least two independent match seeds are required')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    count = max(1, min(len(groups)-1, round(len(groups)*validation_fraction)))
    validation = set(groups[:count])
    return ([r for r in records if r['split_group'] not in validation],
            [r for r in records if r['split_group'] in validation])


def load_grp_bundle(bundle_or_path, player_count=None):
    bundle = (torch.load(bundle_or_path, map_location='cpu', weights_only=True)
              if isinstance(bundle_or_path, (str, Path)) else bundle_or_path)
    if bundle['version'] != GRP_CHECKPOINT_VERSION or bundle['feature_version'] != GRP_FEATURE_VERSION:
        raise ValueError('incompatible GRP checkpoint')
    if player_count is not None and player_count not in bundle['player_counts']:
        raise ValueError('GRP checkpoint was not trained for this player count')
    model = GlobalRewardPredictor(bundle['hidden_size'])
    model.load_state_dict(bundle['model'], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('non-finite GRP checkpoint')
    model.eval().requires_grad_(False)
    return bundle, model


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
