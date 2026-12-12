from types import SimpleNamespace

import numpy as np

from mahjong.rl.evaluate_style import (
    DEFAULT_PROFILE, EVALUATION_PROFILES, MODES, Probe, closed_threat_choice, opponent_order, threat_stage,
)


def test_style_aware_rerouting_and_seat_rotation():
    closed = {"riichi": False, "melds": [SimpleNamespace(open=False)]}
    opened = {"riichi": False, "melds": [SimpleNamespace(open=True)]}
    riichi = {"riichi": True, "melds": []}
    assert threat_stage({"players": [opened, closed, closed, closed]}) == 2
    assert threat_stage({"players": [closed, closed, opened, closed]}) == 1
    assert threat_stage({"players": [closed, opened, riichi, closed]}) == 0
    assert EVALUATION_PROFILES["style-aware"] == {
        "aggressive": "riichi", "balanced": "riichi", "defensive": "riichi-open",
    }
    assert EVALUATION_PROFILES[DEFAULT_PROFILE] == {
        "aggressive": "riichi", "balanced": "riichi", "defensive": "limited",
    }
    assert EVALUATION_PROFILES["defensive-full"]["defensive"] == "full"

    slots = ("human", "historical-a", "historical-b")
    for ordinal in range(3):
        for seat in range(4):
            order = opponent_order(slots, ordinal, seat)
            assert seat not in order
            assert tuple(order[(seat+i) % 4] for i in range(1,4)) == slots[ordinal:] + slots[:ordinal]


def test_same_state_probe_toggles_only_defensive_outputs():
    aggressive = SimpleNamespace(choose=lambda _: 0)
    balanced = SimpleNamespace(choose=lambda _: 1)
    defensive = SimpleNamespace(choose=lambda _: 2)
    reranker = SimpleNamespace(choose=lambda _g, _d, _a, **_info: 0)
    probe = Probe([aggressive, balanced, defensive], "defensive", 1, 0)

    # The source played action 0 against riichi and action 2 with no riichi.
    probe.observe(None, None, 2, 0, reranker, {}, 0)
    probe.observe(None, None, 2, 2, reranker, {}, 1)
    probe.observe(None, None, 2, 2, reranker, {}, 2)
    np.testing.assert_array_equal(probe.data[..., 0], np.ones((3, 3, 3)))
    np.testing.assert_array_equal(probe.data[:, :, 1, 1], [[0,0,0],[1,0,0],[1,1,0]])
    np.testing.assert_array_equal(probe.data[:, :, 0, 1], [[0,0,0],[1,1,1],[1,1,1]])


def test_closed_gate_preserves_ukeire_and_existing_declaration():
    def action(tile, kind=0):
        return SimpleNamespace(kind=kind, tile=SimpleNamespace(type=tile))

    decision = SimpleNamespace(
        actions=[action(0), action(1), action(2), action(0, 1), action(2, 1)],
        analysis=np.array([[0, 5], [0, 4], [0, 5]]),
    )
    assert closed_threat_choice(decision, 0, 1) == 0
    assert closed_threat_choice(decision, 0, 2) == 2
    assert closed_threat_choice(decision, 1, 2) == 2
    assert closed_threat_choice(decision, 3, 2) == 3
    assert closed_threat_choice(decision, 3, 4) == 4
    assert closed_threat_choice(decision, 0, 4) == 4


def test_limited_probe_gates_only_closed_defensive_proposals():
    actors = [SimpleNamespace(choose=lambda _, i=i: i) for i in range(3)]
    decision = SimpleNamespace(
        actions=[SimpleNamespace(kind=0, tile=SimpleNamespace(type=i)) for i in range(3)],
        analysis=np.array([[0, 4], [0, 5], [0, 5]]),
    )
    reranker = SimpleNamespace(choose=lambda *_args, **_kwargs: 0)
    probe = Probe(actors, "defensive", 1, 0, modes=(*MODES, "limited"))
    probe.observe(None, decision, 2, 0, reranker, {}, 0)
    probe.observe(None, decision, 2, 0, reranker, {}, 1)
    probe.observe(None, decision, 2, 2, reranker, {}, 2)
    np.testing.assert_array_equal(probe.data[:, :, 1, 1], [[0,0,0,0],[1,0,0,0],[1,1,0,1]])
    np.testing.assert_array_equal(probe.data[:, :, 0, 1], [[0,0,0,0],[1,1,1,1],[1,1,1,1]])


def test_match_receipt_counts_observed_open_hands(monkeypatch):
    from mahjong.rl import evaluate_style as evaluator

    closed = {"riichi": False, "melds": []}
    opened = {"riichi": False, "melds": [SimpleNamespace(open=True)]}
    game = SimpleNamespace(
        phase=evaluator.core.Phase.REACTION,
        observe_info=lambda seat: {"players": [closed, opened, closed, closed]},
    )
    choice = SimpleNamespace(kind=0, tile=SimpleNamespace(type=4))
    decisions = iter([
        SimpleNamespace(seat=3, actions=(SimpleNamespace(kind=0), SimpleNamespace(kind=2))),
        SimpleNamespace(seat=2, actions=(choice,), hand_number=0, analysis=np.zeros((34,2))),
    ])

    def next_decision():
        d = next(decisions, None)
        if d is not None and d.seat == 2:
            game.phase = evaluator.core.Phase.DISCARD
        return d

    result = {
        "settlement": {"placements": [0,1,2,3], "raw_points": [25000]*4},
        "hand_results": [{"reason":"EndReason.EXHAUSTIVE_DRAW", "winners": [], "riichi": [False]*4,
                          "exhaustive_tenpai": [False]*4, "point_deltas": [0]*4}],
        "transitions": 2,
    }
    env = SimpleNamespace(match=SimpleNamespace(game=game), next_decision=next_decision,
                          step=lambda action: None, summary=lambda: result)
    monkeypatch.setattr(evaluator, "MatchEnv", lambda **kwargs: env)
    learner = SimpleNamespace(choose=lambda decision: 0, max_hands=8)
    opponent = SimpleNamespace(choose=lambda decision, generator: 1)

    receipt = evaluator.evaluate_match(
        learner, {s:opponent for s in (0,1,3)}, 1234, 2, None, "riichi",
    )
    assert receipt["calls"][3] == {"offered":1, "selected":1, "opened_hands":1}
    assert receipt["calls"][0]["opened_hands"] == 0
