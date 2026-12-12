from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import mahjong_core as core
import mahjong_training

from mahjong.rl.grp import (load_grp_bundle, make_record, potential_rewards,
                            read_records, round_features, split_records)
from mahjong.rl.models import PolicyNetwork
from mahjong.rl.models.grp import GlobalRewardPredictor
from mahjong.rl.models.oracle import OracleGuidedPolicy, oracle_keep_probability
from mahjong.rl.ppo import PPOConfig, PPOTrainer
from mahjong.rl.public_policy import load_public_policy, save_public_policy
from mahjong.rl.train_grp import train


@pytest.fixture(scope='module')
def grp_path(tmp_path_factory):
    directory = tmp_path_factory.mktemp('actual_selfplay_grp')
    with PPOTrainer(PPOConfig(seed=70000, channels=4, blocks=1, matches_per_update=4)) as trainer:
        _, summaries = trainer.collect()
    data = directory / 'matches.jsonl'
    data.write_text(''.join(json.dumps(make_record(s))+'\n' for s in summaries))
    checkpoint = directory / 'grp.pt'
    train(data, checkpoint, epochs=2, hidden_size=8)
    return checkpoint


def test_grp_training_split_and_causal_prefixes(grp_path):
    bundle, model = load_grp_bundle(grp_path, 4)
    provenance = bundle['provenance']
    assert not set(provenance['train_groups']) & set(provenance['validation_groups'])
    assert provenance['sources'] == ['self_play']
    assert not provenance['high_level_human_pretraining']
    records = read_records(provenance['source_path'])
    training, validation = split_records(records)
    assert len(training) == 3 and len(validation) == 1
    duplicate = Path(grp_path).with_name('duplicates.jsonl')
    duplicate.write_text(json.dumps(records[0])+'\n'+json.dumps(records[0])+'\n')
    with pytest.raises(ValueError, match='duplicate'):
        read_records(duplicate)
    x = torch.tensor(records[0]['features'])
    future = x.clone()
    future[:, 2:] += 100
    with torch.inference_mode():
        torch.testing.assert_close(model(x)[:, :2], model(future)[:, :2], rtol=0, atol=0)
    assert all(not p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match='player count'):
        load_grp_bundle(grp_path, 3)


def test_potential_rewards_telescope_with_discount_and_terminal_anchor():
    base = np.array([0., 0., 1.])
    potentials = np.array([.3, -.2, .7])
    for gamma in (1.0, .9, 0.0):
        shaped = potential_rewards(base, potentials, gamma)
        weights = gamma ** np.arange(3)
        np.testing.assert_allclose(weights @ shaped, weights @ base - potentials[0], atol=1e-7)
    np.testing.assert_allclose(potential_rewards([0, 1], [0, .8]), [.8, .2])


@pytest.mark.parametrize('three_player', [False, True])
def test_native_training_oracle_has_only_opponent_counts_and_live_histogram(three_player):
    engine = core.RiichiEngine(41, three_player)
    n = engine.player_count
    public = np.empty((34,64), dtype=np.float32)
    engine.get_obs_matrix(public, 0)
    before = public.copy()
    for seat in range(n):
        oracle = np.full((16,34), -1, dtype=np.float32)
        assert mahjong_training.get_oracle_matrix(engine, oracle, seat) is oracle
        for relative in range(1,n):
            hand = engine.observe_info((seat+relative) % n)['concealed']
            expected = np.bincount([t.type for t in hand], minlength=34)
            np.testing.assert_array_equal(oracle[(relative-1)*4:relative*4].sum(0), expected)
        if n == 3:
            assert not oracle[8:12].any()
        assert oracle[12:].sum() == engine.observe_info(seat)['live_remaining']
        assert set(np.unique(oracle)) <= {0., 1.}
    engine.get_obs_matrix(public, 0)
    np.testing.assert_array_equal(before, public)
    assert not hasattr(engine, 'get_oracle_matrix')
    with pytest.raises(ValueError):
        mahjong_training.get_oracle_matrix(engine, np.zeros((16,34), dtype=np.float64), 0)
    with pytest.raises(ValueError):
        mahjong_training.get_oracle_matrix(engine, np.zeros((16,34), dtype=np.float32), n)


def test_oracle_mask_is_reused_and_zero_mask_equals_public_actor():
    torch.manual_seed(4)
    guided = OracleGuidedPolicy(channels=4, blocks=1).eval()
    args = (torch.randn(2,64,34), torch.ones(2,3), torch.randn(2,4,47),
            torch.ones(2,4,dtype=torch.bool), torch.randn(2,16))
    oracle = torch.randn(2,16,34)
    zero = torch.zeros_like(oracle,dtype=torch.bool)
    with torch.inference_mode():
        expected = guided.actor(*args)
        actual = guided(*args, oracle=oracle, oracle_mask=zero)
        hidden_changed = guided(*args, oracle=torch.full_like(oracle,float('nan')), oracle_mask=zero)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            torch.testing.assert_close(hidden_changed[key], expected[key], rtol=0, atol=0)
        mask = torch.rand_like(oracle) < .5
        first = guided(*args, oracle=oracle, oracle_mask=mask)
        second = guided(*args, oracle=oracle, oracle_mask=mask)
        torch.testing.assert_close(first['candidate_logits'],second['candidate_logits'],rtol=0,atol=0)
    with pytest.raises(TypeError):
        guided.actor(*args, oracle=oracle)
    assert [oracle_keep_probability(i,2) for i in range(4)] == [1.,.5,0.,0.]


def test_zero_keep_does_not_read_hidden_state_and_public_export(tmp_path, monkeypatch):
    import mahjong.rl.sampling as sampling
    def forbidden(*args):
        raise AssertionError('hidden input was read at zero keep probability')
    monkeypatch.setattr(sampling, '_read_oracle', forbidden)
    trainer = PPOTrainer(PPOConfig(seed=13,channels=4,blocks=1,epochs=1,oracle_anneal_updates=1))
    trainer.updates = 1
    samples, summaries = trainer.collect()
    assert summaries[0]['oracle_keep_probability'] == 0
    assert all(not s.oracle.any() and not s.oracle_mask.any() for s in samples)
    trainer.update(samples)
    path = tmp_path/'public.pt'
    save_public_policy(trainer,path)
    public, artifact = load_public_policy(path)
    assert type(public) is PolicyNetwork
    assert artifact['oracle_annealing_complete']
    assert not any('adapter' in k or 'oracle' in k for k in artifact['model'])


def test_grp_shaping_preserves_final_reward_and_frozen_weights(grp_path):
    trainer = PPOTrainer(PPOConfig(seed=91,channels=4,blocks=1,epochs=1,grp_checkpoint=str(grp_path)))
    before = {k:v.clone() for k,v in trainer.grp_model.state_dict().items()}
    samples, summaries = trainer.collect()
    offset = 0
    for seat,length in enumerate(summaries[0]['seat_decisions']):
        trajectory = samples[offset:offset+length]
        offset += length
        assert trajectory[0].potential == 0
        assert trajectory[-1].base_reward == summaries[0]['terminal_rewards'][seat]
        np.testing.assert_allclose(sum(s.reward for s in trajectory), trajectory[-1].base_reward, atol=1e-6)
        assert all(s.base_reward == 0 for s in trajectory[:-1])
    trainer.update(samples)
    for key, value in trainer.grp_model.state_dict().items():
        assert torch.equal(before[key],value)


def test_combined_mp_grp_oracle_resume_is_exact(grp_path, tmp_path):
    # Copy/delete external GRP file after saving: resume must use embedded bundle.
    local_grp = tmp_path/'grp.pt'
    local_grp.write_bytes(Path(grp_path).read_bytes())
    cfg = PPOConfig(seed=22,channels=4,blocks=1,epochs=1,minibatch_size=512,
                    matches_per_update=2,num_workers=2,oracle_anneal_updates=2,grp_checkpoint=str(local_grp))
    with PPOTrainer(cfg) as trainer:
        trainer.train_update()
        checkpoint = tmp_path/'combined.pt'
        trainer.save_checkpoint(checkpoint)
        expected_metrics, expected_games = trainer.train_update()
        expected = {k:v.clone() for k,v in trainer.model.state_dict().items()}
    local_grp.unlink()
    with PPOTrainer.load_checkpoint(checkpoint) as resumed:
        actual_metrics, actual_games = resumed.train_update()
        assert expected_metrics == actual_metrics
        assert expected_games == actual_games
        for key,value in resumed.model.state_dict().items():
            assert torch.equal(expected[key],value), key
        assert resumed.updates == 2 and resumed.matches == 4


def test_changing_oracle_after_sampling_is_rejected():
    trainer = PPOTrainer(PPOConfig(seed=9,channels=4,blocks=1,epochs=1,oracle_anneal_updates=2))
    samples,_ = trainer.collect()
    samples[0].oracle += 100
    with pytest.raises(RuntimeError,match='off-policy'):
        trainer.update(samples)
