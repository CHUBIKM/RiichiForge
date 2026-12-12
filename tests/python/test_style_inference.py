from types import SimpleNamespace

import mahjong_core as core
import numpy as np

from mahjong.rl.inference import StyleInference


def test_inference_routes_public_threats_and_preserves_other_actions():
    closed = {"riichi": False, "melds": []}
    opened = {"riichi": False, "melds": [SimpleNamespace(open=True)]}
    riichi = {"riichi": True, "melds": []}
    info = {"players": [closed, closed, closed, closed]}
    game = SimpleNamespace(phase=core.Phase.DISCARD, observe_info=lambda _: info)
    actions = [SimpleNamespace(kind=1, tile=SimpleNamespace(type=0)),
               SimpleNamespace(kind=0, tile=SimpleNamespace(type=1))]
    decision = SimpleNamespace(seat=0, actions=actions, analysis=np.array([[0, 5], [0, 4]]))
    actor = SimpleNamespace(choose=lambda _: 0)
    reranker = SimpleNamespace(choose=lambda *_args, **_kwargs: 1)
    defense = StyleInference(actor, reranker, "defensive")
    aggressive = StyleInference(actor, reranker, "aggressive")
    balanced = StyleInference(actor, reranker, "balanced")

    blocked = defense.select(game, decision)
    assert blocked.stage == 2 and blocked.action == 0 and blocked.closed_gate_rejected
    for stage, opponent in ((1, opened), (0, riichi)):
        info["players"][1] = opponent
        selected = defense.select(game, decision)
        assert selected.stage == stage and selected.action == 1 and not selected.closed_gate_rejected
        for policy in (aggressive, balanced):
            assert policy.choose(game, decision) == (1 if stage == 0 else 0)

    game.phase = core.Phase.REACTION
    untouched = defense.select(game, decision)
    assert untouched.action == untouched.original == 0
    assert untouched.stage is None and untouched.info is None


def test_explicit_inference_profiles_and_timing_use_the_same_action():
    player = {"riichi": False, "melds": []}
    game = SimpleNamespace(phase=core.Phase.DISCARD, observe_info=lambda _: {"players": [player] * 4})
    actions = [SimpleNamespace(kind=0, tile=SimpleNamespace(type=i)) for i in range(2)]
    decision = SimpleNamespace(seat=0, actions=actions, analysis=np.array([[0, 5], [0, 4]]))
    actor = SimpleNamespace(choose=lambda _: 0)
    reranker = SimpleNamespace(choose=lambda *_args, **_kwargs: 1)
    for profile, expected in (("defensive-limited", 0), ("style-aware", 0), ("defensive-full", 1)):
        policy = StyleInference(actor, reranker, "defensive", profile=profile)
        timings = []
        result = policy.select(game, decision, timing_observer=lambda *row: timings.append(row))
        assert result.action == policy.choose(game, decision) == expected
        assert len(timings) == 1
        stage, actor_ns, route_ns = timings[0]
        assert stage == 2 and actor_ns >= 0 and route_ns >= 0
