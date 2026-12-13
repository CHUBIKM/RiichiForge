"""Public action inference with the default style reranker."""

from pathlib import Path
from time import perf_counter_ns

from .policy_pool import FrozenPolicy
from .public_policy import load_public_policy
from .public_risk import PublicRiskReranker
from .rewards import STYLE_PRESETS
from .style_rerank import DEFAULT_PROFILE, EVALUATION_PROFILES, route_action


def load_style_actor(path, name, style=None):
    model, artifact = load_public_policy(path, expected_rules="mahjong_soul")
    cfg = artifact["config"]
    if cfg["three_player"] or not cfg["lookahead"] or artifact.get("observation_version") != 2:
        raise ValueError("style reranking requires a four-player NextGen artifact with lookahead")
    if style is None:
        vector = tuple(cfg["style"])
        style = next((key for key, value in STYLE_PRESETS.items() if tuple(value) == vector), None)
        if style is None:
            raise ValueError("specify a style for a policy with a custom style vector")
    if style not in STYLE_PRESETS:
        raise ValueError(f"unknown policy style: {style}")
    actor = FrozenPolicy(name, model.requires_grad_(False), STYLE_PRESETS[style], False, True, cfg["max_hands"])
    return actor, artifact, style


class StyleInference:
    def __init__(self, actor, reranker, style, *, profile=DEFAULT_PROFILE):
        self.actor = actor
        self.reranker = reranker
        self.style = style
        self.profile = profile
        self.mode = EVALUATION_PROFILES[profile][style]

    @classmethod
    def load(cls, policy_path, risk_dir, *, style=None):
        actor, artifact, style = load_style_actor(policy_path, "inference", style)
        return cls(actor, PublicRiskReranker(Path(risk_dir)), style), artifact

    def select(self, game, decision, *, timing_observer=None):
        if timing_observer is None:
            return route_action(game, decision, self.actor.choose(decision), self.reranker, self.mode)
        start = perf_counter_ns()
        original = self.actor.choose(decision)
        actor_done = perf_counter_ns()
        selection = route_action(game, decision, original, self.reranker, self.mode)
        timing_observer(selection.stage, actor_done - start, perf_counter_ns() - actor_done)
        return selection

    def choose(self, game, decision):
        return self.select(game, decision).action
