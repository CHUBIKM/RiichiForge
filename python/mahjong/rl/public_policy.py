"""Deployable actor checkpoint: no privileged adapter, GRP or hidden-input API."""

from pathlib import Path
import torch
import mahjong_core as core
from .env import MATCH_CONTEXT_VERSION
from .models import PolicyNetwork
from .rewards import STYLE_REWARD_VERSION


def save_public_policy(trainer, path):
    cfg = trainer.config
    config = {name: getattr(cfg, name) for name in
              ('channels', 'blocks', 'three_player', 'lookahead', 'max_hands', 'style')}
    if getattr(cfg, "tile_head_lr", 0):
        config["tile_head"] = True
    if getattr(cfg, "fp32_projection", False):
        config["fp32_projection"] = True
    artifact = {'version': 1, 'observation_version': core.OBSERVATION_VERSION,
                'match_context_version': MATCH_CONTEXT_VERSION, 'config': config,
                'model': {k: v.detach().cpu() for k, v in trainer.public_model.state_dict().items()},
                'training_updates': trainer.updates,
                'objective': {'style_reward_version': STYLE_REWARD_VERSION,
                              'style_reward_scale': cfg.style_reward_scale,
                              'style_sampling':cfg.style_sampling},
                'oracle_annealing_complete': not cfg.oracle_anneal_updates or trainer.updates > cfg.oracle_anneal_updates}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, path)


def load_public_policy(path):
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if (artifact['version'] != 1 or artifact['observation_version'] != core.OBSERVATION_VERSION or
            artifact['match_context_version'] != MATCH_CONTEXT_VERSION):
        raise ValueError('incompatible public policy artifact')
    cfg = artifact['config']
    # Reading a snapshot between updates must not change the next CPU
    # minibatch permutation. All freshly initialized weights are overwritten.
    with torch.random.fork_rng(devices=[]):
        model = PolicyNetwork(channels=cfg['channels'], blocks=cfg['blocks'], tile_head=cfg.get('tile_head', False))
    model.heads.fp32_projection = cfg.get("fp32_projection", False)
    model.load_state_dict(artifact['model'], strict=True)
    return model.eval(), artifact
