import numpy as np
import pytest
import mahjong_core as core

from mahjong.rl.env import MATCH_CONTEXT_DIM, MatchEnv


def run_match(seed, three_player=False):
    env = MatchEnv(seed, three_player, dealer=1)
    rng = np.random.default_rng(seed)
    signatures = []
    snapshot = None
    while (decision := env.next_decision()) is not None:
        assert decision is env.next_decision()
        assert decision.context.shape == (MATCH_CONTEXT_DIM,)
        assert decision.observation.shape == (64, 34)
        assert np.isfinite(decision.observation).all()
        assert np.isfinite(decision.candidates).all()
        if snapshot is None:
            snapshot = decision.observation, decision.observation.copy()
        signatures.append((decision.seat, decision.candidates.tobytes(), decision.context.tobytes()))
        env.step(int(rng.integers(len(decision.actions))))
    assert snapshot is not None
    np.testing.assert_array_equal(*snapshot)
    assert env.done
    assert env.next_decision() is None
    return env.summary(), signatures


@pytest.mark.parametrize('three_player', [False, True])
def test_complete_match_replay_and_settlement(three_player):
    summary, signatures = run_match(854, three_player)
    replay, replay_signatures = run_match(854, three_player)
    assert summary == replay and signatures == replay_signatures
    n = summary['player_count']
    ranks = summary['settlement']['placements'][:n]
    assert sorted(ranks) == list(range(n))
    assert len(summary['hand_results']) == summary['hands']
    assert summary['hands'] >= 2 * n  # selected seeded fixtures must span East+South
    assert any(h['round_index'] >= 1 for h in summary['hand_results'])
    assert sum(summary['settlement']['raw_points'][:n]) == n * (35000 if three_player else 25000)


def test_match_safety_limits_and_action_validation():
    env = MatchEnv(4, max_transitions=1)
    with pytest.raises(RuntimeError):
        env.step(0)
    first = env.next_decision()
    with pytest.raises(ValueError):
        env.step(len(first.actions))
    assert env.next_decision() is first
    env.step(0)
    with pytest.raises(RuntimeError, match='not terminal'):
        while (decision := env.next_decision()) is not None:
            env.step(0)
    assert not env.done
    with pytest.raises(RuntimeError):
        env.summary()
    with pytest.raises(ValueError):
        env.reset(4, 4)


def test_native_match_lifetime_and_completion_guard():
    match = core.MatchEngine(10)
    game = match.game
    del match  # reference_internal must keep owning Match alive.
    assert len(game.observe_info(0)['concealed']) == 14
    match = core.MatchEngine(10)
    assert not match.advance(11)
    with pytest.raises(ValueError):
        match.settlement()
