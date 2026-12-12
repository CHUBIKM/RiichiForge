import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mahjong.rl.pbt_trainer import PBTConfig,PBTTrainer
from mahjong.rl.policy_pool import FrozenPolicy,diversity_fitness,evaluate_pool
from mahjong.rl.ppo import PPOConfig,PPOTrainer
from mahjong.rl.public_policy import load_public_policy
from mahjong.rl.rewards import (STYLE_PRESETS,assign_style_rewards,behavior_statistics,
                                 hand_signals,style_hand_rewards)


def hand(reason='EndReason.RON',winners=(0,),loser=1,han=6,yakuman=0):
    return {'reason':reason,'winners':list(winners),'loser':loser,
            'win_han':[han,0,0,0],'win_yakuman':[yakuman,0,0,0],
            'riichi':[True,False,False,False]}


def test_style_rewards_use_actual_han_and_preserve_penalty_sign():
    summary = {'hand_results':[hand()]}
    aggressive = style_hand_rewards(summary,0,STYLE_PRESETS['aggressive'],.1)[0]
    defensive = style_hand_rewards(summary,0,STYLE_PRESETS['defensive'],.1)[0]
    assert aggressive > defensive > 0
    assert style_hand_rewards(summary,1,STYLE_PRESETS['defensive'],.1)[0] < \
        style_hand_rewards(summary,1,STYLE_PRESETS['aggressive'],.1)[0] < 0
    assert hand_signals(hand(han=0,yakuman=2),0)[2] == 26
    yakuman = {'hand_results':[hand(han=0,yakuman=2)]}
    np.testing.assert_allclose(style_hand_rewards(yakuman,0,(0,0,1),1),[1])
    stats = behavior_statistics([summary],[0])
    assert stats['wins'] == 1 and stats['average_han_on_win'] == 6
    assert stats['riichi_rate'] == stats['hand_win_rate'] == 1
    zero = behavior_statistics([summary],[2])
    assert zero['average_han_on_win'] is None
    missing = {'hand_results':[{'reason':'EndReason.RON','winners':[0],'loser':1}]}
    with pytest.raises(ValueError,match='actual win scoring'):
        style_hand_rewards(missing,0,(1,1,1),1)
    assert style_hand_rewards(missing,0,(1,1,1),0)[0] == 0


def test_style_credit_never_assigns_earlier_outcomes_to_future_decisions():
    trajectory = [SimpleNamespace(hand_number=k) for k in (1,1,3)]
    rewards,unassigned = assign_style_rewards(trajectory,[.1,.2,.3,.4])
    np.testing.assert_allclose(rewards,[0,.5,.4])
    assert unassigned == pytest.approx(.1)


def test_diversity_normalizes_han_excludes_self_and_handles_singleton():
    fitness,diversity = diversity_fitness([0,0],[[0,0,0,0],[0,0,13,0]],.5)
    np.testing.assert_allclose(diversity,[.5,.5])
    np.testing.assert_allclose(fitness,[.25,.25])
    np.testing.assert_array_equal(diversity_fitness([.7],[[0,0,0,0]])[0],[.7])
    with pytest.raises(ValueError):
        diversity_fitness([0],[[float('nan'),0,0,0]])


def test_mixed_opponents_store_only_learner_samples_and_do_not_update_pool():
    cfg = PPOConfig(seed=44,channels=4,blocks=1,epochs=1,matches_per_update=2,
                    num_workers=2,style_reward_scale=.1,oracle_anneal_updates=2)
    with PPOTrainer(replace(cfg,seed=45,oracle_anneal_updates=0)) as other:
        opponent = FrozenPolicy.from_trainer('fixed',other)
    before = {k:v.clone() for k,v in opponent.model.state_dict().items()}
    with PPOTrainer(cfg) as trainer:
        samples,summaries = trainer.collect([opponent])
        assert samples
        assert [s['learner_seat'] for s in summaries] == [0,1]
        assert [s['initial_dealer'] for s in summaries] == [0,0]
        for summary in summaries:
            assert summary['opponent_pool'] == ['fixed']
            assert sum(n > 0 for n in summary['seat_decisions']) == 1
            assert summary['seat_decisions'][summary['learner_seat']] > 0
        assert all(s.oracle is not None and s.oracle_mask.all() for s in samples)
        for sample in samples:
            assert sample.base_reward == pytest.approx(sample.rank_reward+sample.style_reward)
        trainer.update(samples)
    for key,value in opponent.model.state_dict().items():
        assert torch.equal(before[key],value)


def test_pool_matrix_is_seat_balanced_and_does_not_consume_training_rng():
    with PBTTrainer(PBTConfig(population_size=2),PPOConfig(channels=4,blocks=1,epochs=1)) as population:
        rng = torch.get_rng_state().clone()
        result = evaluate_pool(population.snapshots(),[982345])
        assert torch.equal(rng,torch.get_rng_state())
        assert result['matrix_match_counts'] == [[0,4],[4,0]]
        assert result['matches'] == 16
        for i,name in enumerate(result['policy_names']):
            assert result['rank_score_matrix'][i][i] is None
            for opponent in result['policy_names']:
                if name == opponent:
                    continue
                records = [r for r in result['records'] if r['learner'] == name and r['opponent'] == opponent]
                assert sorted(r['learner_seat'] for r in records) == [0,1,2,3]
                assert {r['initial_dealer'] for r in records} == {0}
        assert not result['psro_meta_solver'] and not result['style_behavior_validated']


def test_pbt_exploit_copies_optimizer_without_alias_and_preserves_independent_streams():
    pbt = PBTConfig(population_size=4,mutation_sigma=0)
    with PBTTrainer(pbt,PPOConfig(channels=4,blocks=1,epochs=1,style_reward_scale=.1)) as population:
        for member in population.members:
            torch.set_rng_state(member.torch_rng)
            member.trainer.train_update()
            member.torch_rng = torch.get_rng_state().clone()
        donor,recipient = population.members[0],population.members[3]
        matches = recipient.trainer.matches
        rng = recipient.torch_rng.clone()
        events = population.exploit_explore({'members':{m.name:{'fitness':-i} for i,m in enumerate(population.members)}})
        assert events[0]['donor'] == donor.name and events[0]['recipient'] == recipient.name
        assert recipient.trainer.config.style == donor.trainer.config.style
        assert recipient.trainer.matches == matches
        assert torch.equal(recipient.torch_rng,rng)
        for key,value in recipient.trainer.model.state_dict().items():
            assert torch.equal(value,donor.trainer.model.state_dict()[key])
        donor_state = donor.trainer.optimizer.state_dict()['state']
        copied_state = recipient.trainer.optimizer.state_dict()['state']
        assert donor_state
        for key in donor_state:
            for field in ('exp_avg','exp_avg_sq'):
                assert torch.equal(donor_state[key][field],copied_state[key][field])
                assert donor_state[key][field].data_ptr() != copied_state[key][field].data_ptr()


def test_pbt_generation_resume_is_exact_and_exports_public_pool(tmp_path):
    cfg = PBTConfig(population_size=2)
    ppo = PPOConfig(seed=78,channels=4,blocks=1,epochs=1,matches_per_update=1,
                    num_workers=1,style_reward_scale=.1)
    with PBTTrainer(cfg,ppo) as population:
        population.generation_step()
        checkpoint = tmp_path/'population.pt'
        population.save_checkpoint(checkpoint)
        expected_report = population.generation_step()
        expected = [copy.deepcopy(m.trainer.model.state_dict()) for m in population.members]
        expected_rng = copy.deepcopy(population.rng.bit_generator.state)
    with PBTTrainer.load_checkpoint(checkpoint) as resumed:
        actual_report = resumed.generation_step()
        assert actual_report == expected_report
        assert resumed.rng.bit_generator.state == expected_rng
        for member,weights in zip(resumed.members,expected):
            for key,value in member.trainer.model.state_dict().items():
                assert torch.equal(value,weights[key]),key
        manifest = resumed.export_pool(tmp_path/'pool')
        assert not manifest['behavior_validated']
        for member in manifest['members']:
            model,artifact = load_public_policy(tmp_path/'pool'/member['file'])
            assert list(artifact['config']['style']) == member['style']
            assert not any('adapter' in key for key in model.state_dict())
        holdout = resumed.evaluate_holdout()
        assert not set(holdout['seeds']) & resumed.training_seeds
        assert not set(holdout['seeds']) & resumed.selection_seeds


def test_failed_generation_rolls_back_all_members_and_counters(monkeypatch):
    with PBTTrainer(PBTConfig(population_size=2),PPOConfig(channels=4,blocks=1,epochs=1)) as population:
        original = copy.deepcopy(population.checkpoint_state())
        def fail(*args):
            raise RuntimeError('injected member failure')
        monkeypatch.setattr(population.members[1].trainer,'train_update',fail)
        with pytest.raises(RuntimeError,match='injected'):
            population.generation_step()
        assert population.generation == 0 and not population._busy
        assert not population.training_seeds
        assert population.rng.bit_generator.state == original['mutation_rng']
        for member,saved in zip(population.members,original['members']):
            assert member.trainer.updates == 0
            for key,value in member.trainer.model.state_dict().items():
                assert torch.equal(value,saved['ppo']['model'][key])


def test_default_population_has_sixteen_independent_models_and_style_genes():
    rng = torch.get_rng_state().clone()
    with PBTTrainer(PBTConfig(),PPOConfig(channels=4,blocks=1,style_reward_scale=.1)) as population:
        assert len(population.members) == 16
        assert {m.initial_style for m in population.members} == set(STYLE_PRESETS)
        assert len({m.trainer.config.seed for m in population.members}) == 16
        addresses = [next(m.trainer.model.parameters()).data_ptr() for m in population.members]
        assert len(set(addresses)) == 16
        assert torch.equal(rng,torch.get_rng_state())
    for kwargs in ({'population_size':1},{'mutation_sigma':-1},{'replacement_fraction':.75},
                   {'selection_seed':5,'holdout_seed':5}):
        with pytest.raises(ValueError):
            PBTConfig(**kwargs)
