import copy

import numpy as np
import pytest
import torch

from mahjong.rl.pbt_trainer import PBTConfig,PBTTrainer
from mahjong.rl.policy_pool import evaluate_ablation_references,evaluate_fixed_references,paired_rank_gate
from mahjong.rl.ppo import PPOConfig
from mahjong.rl.public_policy import load_public_policy
from mahjong.rl.rewards import STYLE_PRESETS


def evaluation(population,tied=False):
    return {'members':{m.name:{'fitness':-i,'wall_rank_scores':[0 if tied else .9-.1*i]*4}
                       for i,m in enumerate(population.members)}}


def test_niches_preserve_all_anchors_and_same_replacement_attempt_budget(tmp_path):
    with PBTTrainer(PBTConfig(style_selection='niche'),PPOConfig(channels=4,blocks=1)) as p:
        for _ in range(12):
            result=evaluation(p)
            events=p.exploit_explore(result)
            assert len(events)==len(p.last_selection_attempts)==4
            assert sorted(m.initial_style for m in p.members).count('aggressive')==6
            for event in events:
                donor=next(m for m in p.members if m.name==event['donor'])
                recipient=next(m for m in p.members if m.name==event['recipient'])
                assert donor.initial_style==recipient.initial_style
            for member in p.members:
                assert member.trainer.config.style==STYLE_PRESETS[member.initial_style]
            p.generation+=1
        p.last_report={'evolution':events,'selection':result}
        manifest=p.export_pool(tmp_path/'pool')
        replaced={row['recipient'] for row in events}
        for role,entry in manifest['representatives'].items():
            assert entry['member'] not in replaced
            assert entry['actual_style']==list(STYLE_PRESETS[role])
            _,artifact=load_public_policy(tmp_path/'pool'/entry['file'])
            assert artifact['config']['style']==STYLE_PRESETS[role]
        state=p.checkpoint_state()
        state['members'][0]['ppo']['config']['style']=(1,1,1)
        with pytest.raises(ValueError,match='anchor drift'):
            PBTTrainer.from_checkpoint_state(state)


def test_paired_guard_accepts_consistent_gain_rejects_ties_and_consumes_no_global_rng():
    rng=torch.get_rng_state().clone()
    recipient=np.array([.5,-.5,.3,-.3])
    assert paired_rank_gate(recipient+.1,recipient)['accepted']
    assert not paired_rank_gate(recipient,recipient)['accepted']
    assert not paired_rank_gate(recipient+1e-15,recipient)['accepted']
    assert not paired_rank_gate([1,-1,1,-1],[0,0,0,0])['accepted']
    assert torch.equal(rng,torch.get_rng_state())
    for a,b in (([0],[0]),([0,1],[0]),([float('nan'),1],[0,0])):
        with pytest.raises(ValueError):paired_rank_gate(a,b)


def test_guarded_ties_do_not_inherit_weights_or_optimizer():
    cfg=PBTConfig(population_size=6,style_selection='niche',selection_mode='ablation_references',
                  selection_rule='robust',selection_seed_count=4)
    with PBTTrainer(cfg,PPOConfig(channels=4,blocks=1)) as p:
        before=[copy.deepcopy(m.trainer.model.state_dict()) for m in p.members]
        assert p.exploit_explore(evaluation(p,tied=True))==[]
        assert len(p.last_selection_attempts)==1
        assert not p.last_selection_attempts[0]['gate']['accepted']
        for member,original in zip(p.members,before):
            assert member.revision==0
            for k,v in original.items():assert torch.equal(v,member.trainer.model.state_dict()[k])


def test_matched_panels_have_equal_records_but_different_selection_objectives():
    with PBTTrainer(PBTConfig(population_size=2),PPOConfig(channels=4,blocks=1)) as p:
        policies=p.snapshots()
        legacy=evaluate_ablation_references(policies,[903112,903113],selection_rule='legacy')
        robust=evaluate_ablation_references(policies,[903112,903113],selection_rule='robust')
        previous=evaluate_fixed_references(policies,[903112])
        assert legacy['matches']==robust['matches']==24
        assert legacy['records']==robust['records']
        for name in legacy['members']:
            l,r=legacy['members'][name],robust['members'][name]
            assert l['fitness']==l['legacy_fitness'] and r['fitness']==r['robust_fitness']
            assert l['rule_panel']==r['rule_panel']
            assert len(r['wall_rank_scores'])==2
            assert l['matches']==r['matches']==8
            for field in ('fitness','rank_score','behavior','diversity'):
                assert l[field]==previous['members'][name][field]
        assert len(robust['selection_diagnostics']['leave_one_rule_seed_out_winners'])==2


def test_niche_robust_generation_resume_includes_gates_and_rng_exactly(tmp_path):
    cfg=PBTConfig(population_size=6,style_selection='niche',selection_mode='ablation_references',
                  selection_rule='robust',selection_seed_count=2,fixed_heuristic_training=True)
    ppo=PPOConfig(seed=71,channels=4,blocks=1,epochs=1,matches_per_update=1,num_workers=1)
    with PBTTrainer(cfg,ppo) as p:
        first=p.generation_step()
        assert first['selection']['matches']==72
        p.save_checkpoint(tmp_path/'p.pt')
        expected=p.generation_step()
        weights=[copy.deepcopy(m.trainer.model.state_dict()) for m in p.members]
    with PBTTrainer.load_checkpoint(tmp_path/'p.pt') as p:
        assert p.generation_step()==expected
        for member,original in zip(p.members,weights):
            for key,value in original.items():assert torch.equal(value,member.trainer.model.state_dict()[key])


def test_invalid_niche_and_noise_configurations_are_rejected():
    for kwargs in ({'style_selection':'niche','population_size':3},
                   {'selection_rule':'robust'}, {'selection_mode':'ablation_references'},
                   {'replacement_gate_quantile':float('nan')},{'style_selection':'unknown'}):
        with pytest.raises(ValueError):PBTConfig(**kwargs)
