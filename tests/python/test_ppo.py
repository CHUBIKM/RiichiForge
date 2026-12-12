from dataclasses import replace

import numpy as np
import pytest
import torch

from mahjong.rl.evaluate import evaluate
from mahjong.rl.ppo import (PPOConfig, PPOTrainer, clipped_policy_loss, compute_gae,
                            placement_rewards, tensor_batch)


def test_gae_respects_terminal_boundaries_and_bootstrap():
    adv, targets = compute_gae([0, 1, 0, -1], [.1, .2, .3, .4], [False, True, False, True],
                               gamma=1, gae_lambda=1, bootstrap=999)
    np.testing.assert_allclose(targets, [1, 1, -1, -1])
    np.testing.assert_allclose(adv, [.9, .8, -1.3, -1.4])
    _, targets = compute_gae([0, .5], [.3, .4], [False, False], gamma=.9, gae_lambda=1, bootstrap=.8)
    np.testing.assert_allclose(targets, [1.098, 1.22])
    np.testing.assert_allclose(placement_rewards([0, 1, 2, 3], 4), [1, 1/3, -1/3, -1])
    np.testing.assert_allclose(placement_rewards([2, 0, 1], 3), [-1, 1, 0])
    with pytest.raises(ValueError):
        placement_rewards([0, 0, 2], 3)


def test_ppo_clips_positive_and_negative_advantages():
    ratios = torch.tensor([1.5, .5], requires_grad=True)
    loss = clipped_policy_loss(ratios.log(), torch.zeros(2), torch.tensor([2., -2.]), .2)
    torch.testing.assert_close(loss, torch.tensor(-.4))  # mean(-2.4, +1.6)
    loss.backward()
    torch.testing.assert_close(ratios.grad, torch.zeros(2))


def test_collection_keeps_seat_trajectories_and_only_final_rewards():
    trainer = PPOTrainer(PPOConfig(seed=23, channels=8, blocks=1, epochs=1, gae_lambda=1))
    samples, summaries = trainer.collect()
    summary = summaries[0]
    offset = 0
    for seat, length in enumerate(summary['seat_decisions']):
        trajectory = samples[offset:offset + length]
        offset += length
        assert length > 0
        assert [s.reward for s in trajectory[:-1]] == [0.] * (length - 1)
        assert not any(s.terminal for s in trajectory[:-1])
        assert trajectory[-1].terminal
        assert trajectory[-1].reward == summary['terminal_rewards'][seat]
        np.testing.assert_allclose([s.target for s in trajectory], trajectory[-1].reward, atol=1e-6)
    assert offset == len(samples)
    batch = tensor_batch(samples[:32])
    assert batch['mask'].dtype == torch.bool
    for i, sample in enumerate(samples[:32]):
        assert batch['mask'][i].sum() == len(sample.candidates)
        assert batch['mask'][i, sample.action]
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    metrics = trainer.update(samples)
    assert metrics['optimizer_steps'] > 0
    assert metrics['behavior_log_prob_max_error'] < 1e-4
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())


def test_update_rejects_changed_behavior_policy(tmp_path):
    trainer = PPOTrainer(PPOConfig(seed=3, channels=4, blocks=1, epochs=1))
    samples, _ = trainer.collect()
    with pytest.raises(RuntimeError, match='completed PPO update'):
        trainer.save_checkpoint(tmp_path / 'incomplete.pt')
    with pytest.raises(RuntimeError, match='pending PPO update'):
        trainer.collect()
    samples[0] = replace(samples[0], old_log_prob=samples[0].old_log_prob + .1)
    with pytest.raises(RuntimeError, match='off-policy'):
        trainer.update(samples)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    cfg = PPOConfig(seed=19, channels=8, blocks=1, epochs=1, minibatch_size=256)
    trainer = PPOTrainer(cfg)
    trainer.train_update()
    checkpoint = tmp_path / 'policy.pt'
    trainer.save_checkpoint(checkpoint)
    expected_metrics, expected_games = trainer.train_update()
    expected_weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    resumed = PPOTrainer.load_checkpoint(checkpoint)
    assert resumed.config == cfg
    actual_metrics, actual_games = resumed.train_update()
    assert expected_games == actual_games
    assert expected_metrics == actual_metrics
    for key, value in resumed.model.state_dict().items():
        assert torch.equal(value, expected_weights[key]), key
    assert resumed.updates == resumed.matches == 2


def test_fixed_opponent_evaluation_is_replayable_and_does_not_consume_training_rng():
    trainer = PPOTrainer(PPOConfig(seed=8, channels=4, blocks=1, epochs=1, three_player=True))
    state = torch.get_rng_state().clone()
    seeds = [900001, 900002, 900003]
    first = evaluate(trainer, seeds)
    assert torch.equal(state, torch.get_rng_state())
    assert first == evaluate(trainer, seeds)
    assert len(first['results']) == 3
    assert [r['learner_seat'] for r in first['results']] == [0, 1, 2]
    assert [r['initial_dealer'] for r in first['results']] == [0, 0, 0]
    assert 1 <= first['mean_rank'] <= 3
    assert not first['playing_strength_established']


def test_skip_analysis_and_verify_match_strict_ppo_exactly():
    from mahjong.rl.env import MatchEnv
    env_full = MatchEnv(seed=77, lookahead=False, compute_analysis=True)
    env_fast = MatchEnv(seed=77, lookahead=False, compute_analysis=False)
    for _ in range(12):
        d_full = env_full.next_decision()
        d_fast = env_fast.next_decision()
        assert d_full is not None and d_fast is not None
        assert d_full.analysis is not None and d_fast.analysis is None
        np.testing.assert_array_equal(d_fast.observation, d_full.observation)
        np.testing.assert_array_equal(d_fast.candidates, d_full.candidates)
        np.testing.assert_array_equal(d_fast.context, d_full.context)
        assert len(d_fast.actions) == len(d_full.actions)
        assert [a.kind for a in d_fast.actions] == [a.kind for a in d_full.actions]
        env_full.step(0)
        env_fast.step(0)
    strict = PPOTrainer(PPOConfig(seed=31, channels=8, blocks=1, epochs=2, lookahead=False, verify_behavior_prob=True))
    strict_metrics, strict_games = strict.train_update()
    fast = PPOTrainer(PPOConfig(seed=31, channels=8, blocks=1, epochs=2, lookahead=False, verify_behavior_prob=False))
    fast_metrics, fast_games = fast.train_update()
    assert strict_games == fast_games
    assert fast_metrics['behavior_log_prob_max_error'] == 0.0
    for key in ('loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'optimizer_steps'):
        assert fast_metrics[key] == strict_metrics[key], key
    for key, value in strict.model.state_dict().items():
        assert torch.equal(fast.model.state_dict()[key], value), key


def test_pack_and_slice_rollout_matches_tensor_batch_and_device_amp_validation():
    from mahjong.rl.ppo import pack_rollout, resolve_amp_dtype, resolve_device, slice_rollout
    trainer = PPOTrainer(PPOConfig(seed=41, channels=8, blocks=1, epochs=1, lookahead=False))
    samples, _ = trainer.collect()
    buf = pack_rollout(samples, device=torch.device('cpu'))
    indices = [0, 5, 13, 27, 42, len(samples) - 1]
    sliced = slice_rollout(buf, indices)
    expected = tensor_batch([samples[i] for i in indices])
    for key in ('obs', 'style', 'context', 'candidates', 'mask', 'actions',
                'old_log_prob', 'old_value', 'advantages', 'targets'):
        assert torch.equal(sliced[key], expected[key]), key
    assert sliced['oracle'] is None and sliced['oracle_mask'] is None
    assert resolve_device('cpu') == torch.device('cpu')
    assert resolve_amp_dtype('none', torch.device('cpu')) is None
    assert resolve_amp_dtype('auto', torch.device('cpu')) is None
    assert resolve_amp_dtype('bf16', torch.device('cpu')) == torch.bfloat16
    with pytest.raises(ValueError, match='CUDA'):
        resolve_amp_dtype('fp16', torch.device('cpu'))
    with pytest.raises(ValueError, match='amp_dtype'):
        PPOConfig(amp_dtype='fp8')


def test_global_critic_ctde_zero_sum_isolation_and_public_export(tmp_path):
    from mahjong.rl.public_policy import load_public_policy, save_public_policy
    cfg = PPOConfig(seed=67, channels=8, blocks=2, epochs=1, matches_per_update=2,
                    num_workers=2, envs_per_worker=1, lookahead=False, global_critic=True)
    with PPOTrainer(cfg) as trainer:
        assert trainer.global_critic is not None
        samples, summaries = trainer.collect()
        assert len(summaries) == 2 and len(samples) > 0
        # Zero-sum invariant & strict public actor isolation from hidden oracle tiles.
        obs = torch.from_numpy(samples.obs[:8])
        style = torch.from_numpy(samples.style[:8])
        ctx = torch.from_numpy(samples.context[:8])
        w = int(samples.candidate_counts[:8].max())
        cand = torch.from_numpy(samples.candidates[:8, :w])
        mask = torch.from_numpy(samples.mask[:8, :w])
        oracle_a = torch.from_numpy(samples.oracle[:8])
        oracle_b = oracle_a + 1.0
        with torch.inference_mode():
            v_a = trainer.global_critic(obs, oracle_a, ctx)
            v_b = trainer.global_critic(obs, oracle_b, ctx)
            logits_1 = trainer.public_model(obs, style, cand, mask, ctx, compute_aux=False)['candidate_logits']
            logits_2 = trainer.public_model(obs, style, cand, mask, ctx, compute_aux=False)['candidate_logits']
        assert v_a.shape == (8, 4)
        torch.testing.assert_close(v_a.sum(dim=-1), torch.zeros(8), atol=1e-5, rtol=0.0)
        assert not torch.equal(v_a, v_b)
        assert torch.equal(logits_1, logits_2)

        before_gc = {k: v.clone() for k, v in trainer.global_critic.state_dict().items()}
        metrics = trainer.update(samples)
        assert metrics['optimizer_steps'] > 0
        assert np.isfinite(metrics['critic_mse_self']) and np.isfinite(metrics['critic_mse_all'])
        assert any(not torch.equal(before_gc[k], v) for k, v in trainer.global_critic.state_dict().items())

        # Checkpoint roundtrip preserves global_critic; public_policy export excludes it.
        ckpt = tmp_path / 'ctde.pt'
        pub = tmp_path / 'public.pt'
        trainer.save_checkpoint(ckpt)
        save_public_policy(trainer, pub)

    resumed = PPOTrainer.load_checkpoint(ckpt)
    assert resumed.global_critic is not None
    for k, v in resumed.global_critic.state_dict().items():
        assert torch.isfinite(v).all(), k
    public_model, artifact = load_public_policy(pub)
    assert 'global_critic' not in artifact
    assert not any('global_critic' in k for k in artifact['model'])
    with torch.inference_mode():
        exported_logits = public_model(obs, style, cand, mask, ctx, compute_aux=False)['candidate_logits']
    assert torch.isfinite(exported_logits[mask]).all()
