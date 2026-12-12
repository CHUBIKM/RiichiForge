from dataclasses import replace
import numpy as np
import pytest

from mahjong.rl.ppo import PPOConfig, PPOTrainer


def test_mp_collection_matches_serial_and_owns_snapshots():
    cfg = PPOConfig(seed=42,channels=4,blocks=1,epochs=1,matches_per_update=2)
    with PPOTrainer(cfg) as serial:
        expected, games = serial.collect()
    with PPOTrainer(replace(cfg,num_workers=2)) as parallel:
        actual, actual_games = parallel.collect()
        assert games == actual_games and len(actual) == len(expected)
        for a,b in zip(expected,actual):
            assert a.action == b.action and a.hand_number == b.hand_number
            np.testing.assert_array_equal(a.observation,b.observation)
            np.testing.assert_array_equal(a.candidates,b.candidates)
            np.testing.assert_array_equal(a.context,b.context)
            assert abs(a.old_log_prob-b.old_log_prob) < 1e-5
        assert not np.shares_memory(actual[0].observation,actual[1].observation)
        metrics = parallel.update(actual)
        assert metrics['behavior_log_prob_max_error'] < 1e-4


def test_failed_worker_batch_can_be_retried_without_advancing_counters():
    cfg = PPOConfig(seed=2,channels=4,blocks=1,epochs=1,num_workers=2,matches_per_update=2,max_hands=1)
    with PPOTrainer(cfg) as trainer:
        with pytest.raises(RuntimeError,match='hand limit'):
            trainer.collect()
        assert trainer.matches == trainer.decisions == 0
        assert not trainer._rollout_pending and trainer._sampler is None
        trainer.config = replace(cfg,max_hands=256)
        samples,_ = trainer.collect()
        assert len(samples) > 0
        trainer.update(samples)


def test_mp_multi_env_backfill_matches_serial_ppo():
    cfg = PPOConfig(seed=55, channels=4, blocks=1, epochs=1, matches_per_update=6, lookahead=False)
    with PPOTrainer(cfg) as serial:
        expected, expected_games = serial.collect()
    with PPOTrainer(replace(cfg, num_workers=2, envs_per_worker=2)) as parallel:
        actual, actual_games = parallel.collect()
        stats = parallel._sampler.last_stats
        assert expected_games == actual_games
        assert len(actual) == len(expected)
        assert stats['capacity'] == 4 and stats['max_batch_size'] == 4
        metrics = parallel.update(actual)
        assert metrics['behavior_log_prob_max_error'] < 1e-4
