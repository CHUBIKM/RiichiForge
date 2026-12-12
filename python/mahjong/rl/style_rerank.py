"""Shared public-information action routing for live policies and evaluation."""

from typing import NamedTuple

import mahjong_core as core


STYLES = ("aggressive", "balanced", "defensive")
MODES = ("riichi", "riichi-open", "full")
ENABLED = {"riichi": (0,), "riichi-open": (0, 1), "full": (0, 1, 2), "limited": (0, 1, 2)}
DEFAULT_PROFILE = "defensive-limited"
EVALUATION_PROFILES = {
    "riichi": dict.fromkeys(STYLES, "riichi"),
    DEFAULT_PROFILE: {"aggressive": "riichi", "balanced": "riichi", "defensive": "limited"},
    "style-aware": {"aggressive": "riichi", "balanced": "riichi", "defensive": "riichi-open"},
    "defensive-full": {"aggressive": "riichi", "balanced": "riichi", "defensive": "full"},
}


class ActionSelection(NamedTuple):
    original: int
    action: int
    stage: int | None = None
    info: dict | None = None
    closed_gate_rejected: bool = False


def threat_stage(info):
    rivals = info["players"][1:]
    if any(player["riichi"] for player in rivals):
        return 0
    return 1 if any(meld.open for player in rivals for meld in player["melds"]) else 2


def closed_threat_choice(decision, original, proposed):
    if proposed == original:
        return original
    old, new = decision.actions[original], decision.actions[proposed]
    if int(old.kind) == 1 and int(new.kind) != 1:
        return original
    if decision.analysis[new.tile.type, 1] < decision.analysis[old.tile.type, 1]:
        return original
    return proposed


def route_action(game, decision, original, reranker, mode):
    if game.phase != core.Phase.DISCARD or int(decision.actions[original].kind) not in (0, 1):
        return ActionSelection(original, original)

    info = game.observe_info(decision.seat)
    stage = threat_stage(info)
    proposed = original
    if stage in ENABLED[mode]:
        proposed = reranker.choose(game, decision, original, info=info)
    action = proposed
    if mode == "limited" and stage == 2:
        action = closed_threat_choice(decision, original, proposed)
    return ActionSelection(original, action, stage, info, action != proposed)
