"""Deployable actor checkpoint: no privileged adapter, GRP or hidden-input API."""

from pathlib import Path
import torch
import mahjong_core as core
from .env import MATCH_CONTEXT_VERSION
from .models import PolicyNetwork
from .rewards import STYLE_REWARD_VERSION


def _environment(rules, three_player):
    if rules not in ("mahjong_soul", "mahjax_red_4p") or (three_player and rules != "mahjong_soul"):
        raise ValueError("incompatible policy rules")
    return dict(
        rules=rules,
        players=3 if three_player else 4,
        round_mode="half",
        actions="staged-87" if rules == "mahjax_red_4p" else "native-candidates",
        features=2 if rules == "mahjax_red_4p" else 1,
        auto_win=True,
        skip_sole=True,
        base_reward="terminal_rank",
    )


def save_public_policy(trainer, path):
    cfg = trainer.config
    config = {
        name: getattr(cfg, name)
        for name in ("channels", "blocks", "three_player", "lookahead", "max_hands", "style")
    }
    if getattr(cfg, "tile_head_lr", 0):
        config["tile_head"] = True
    if getattr(cfg, "fp32_projection", False):
        config["fp32_projection"] = True
    contract = _environment(getattr(trainer, "rules", "mahjong_soul"), cfg.three_player)
    artifact = {
        "version": 2,
        "environment": contract,
        "observation_version": core.OBSERVATION_VERSION,
        "match_context_version": MATCH_CONTEXT_VERSION,
        "config": config,
        "model": {k: v.detach().cpu() for k, v in trainer.public_model.state_dict().items()},
        "training_updates": trainer.updates,
        "objective": {
            "style_reward_version": STYLE_REWARD_VERSION,
            "style_reward_scale": cfg.style_reward_scale,
            "style_sampling": cfg.style_sampling,
        },
        "oracle_annealing_complete": not cfg.oracle_anneal_updates
        or trainer.updates > cfg.oracle_anneal_updates,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, path)


def load_public_policy(path, *, expected_rules=None):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (
        artifact["version"] not in (1, 2)
        or artifact["observation_version"] != core.OBSERVATION_VERSION
        or artifact["match_context_version"] != MATCH_CONTEXT_VERSION
    ):
        raise ValueError("incompatible public policy artifact")
    cfg = artifact["config"]
    if artifact["version"] == 1:
        # Before v2 the profile was not recorded. Keep the historical CPU default.
        import warnings

        warnings.warn(
            "v1 policy lacks rule metadata, assuming mahjong_soul", UserWarning, stacklevel=2
        )
        artifact["environment"] = _environment("mahjong_soul", cfg["three_player"])
    env = artifact.get("environment")
    if not isinstance(env, dict) or env != _environment(env.get("rules"), cfg["three_player"]):
        raise ValueError("incompatible policy environment or feature version")
    if expected_rules is not None and env["rules"] != expected_rules:
        raise ValueError(f"policy rules {env['rules']} do not match {expected_rules}")
    # Reading a snapshot between updates must not change the next CPU
    # minibatch permutation. All freshly initialized weights are overwritten.
    with torch.random.fork_rng(devices=[]):
        model = PolicyNetwork(
            channels=cfg["channels"], blocks=cfg["blocks"], tile_head=cfg.get("tile_head", False)
        )
    model.heads.fp32_projection = cfg.get("fp32_projection", False)
    model.load_state_dict(artifact["model"], strict=True)
    return model.eval(), artifact
