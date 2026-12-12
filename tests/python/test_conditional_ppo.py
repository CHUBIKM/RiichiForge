import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mahjong.rl.baselines import ShantenUkeirePolicy
from mahjong.rl.pbt_trainer import PBTConfig,PBTTrainer
from mahjong.rl.ppo import PPOConfig,PPOTrainer,style_update_weights
from mahjong.rl.rewards import STYLE_PRESETS,assign_style_rewards,style_hand_rewards


def test_group_normalization_and_weights_equalize_style_contributions():
    samples=[]
    for z,values in zip(STYLE_PRESETS.values(),([1,3],[10,12,14,16],[-1,0,1])):
        samples += [SimpleNamespace(style=np.array(z,dtype=np.float32),advantage=v) for v in values]
    normalized,weights=style_update_weights(samples,True)
    styles=np.stack([s.style for s in samples])
    for z in np.unique(styles,axis=0):
        indices=(styles==z).all(1)
        assert abs(normalized[indices].mean())<1e-6
        assert normalized[indices].std()==pytest.approx(1)
        assert weights[indices].sum()==pytest.approx(len(samples)/3)
    assert [s.advantage for s in samples]==[1,3,10,12,14,16,-1,0,1]


def test_each_episode_keeps_its_z_and_rewards_with_balanced_seat_coverage():
    cfg=PPOConfig(seed=929,channels=4,blocks=1,epochs=1,matches_per_update=12,
                  num_workers=2,style_sampling='balanced',style_reward_scale=.1,gae_lambda=1)
    with PPOTrainer(cfg) as trainer:
        samples,games=trainer.collect([ShantenUkeirePolicy()])
        offset=0;coverage={z:[] for z in STYLE_PRESETS.values()}
        for index,game in enumerate(games):
            z=tuple(STYLE_PRESETS.values())[index%3]
            assert game['learner_style']==list(z)
            coverage[z].append(game['learner_seat'])
            n=game['seat_decisions'][game['learner_seat']];trajectory=samples[offset:offset+n];offset+=n
            assert all(np.array_equal(s.style,np.array(z,dtype=np.float32)) for s in trajectory)
            expected,_=assign_style_rewards(trajectory,style_hand_rewards(game,game['learner_seat'],z,.1))
            np.testing.assert_allclose([s.style_reward for s in trajectory],expected)
        assert offset==len(samples)
        assert all(sorted(seats)==[0,1,2,3] for seats in coverage.values())
        metrics=trainer.update(samples)
        assert metrics['style_groups']==3 and metrics['behavior_log_prob_max_error']<1e-4
        assert sum(metrics[f'style_samples_{role}'] for role in STYLE_PRESETS)==len(samples)


def test_conditional_checkpoint_resume_and_v3_default_compatibility(tmp_path):
    cfg=PPOConfig(seed=19,channels=4,blocks=1,epochs=1,matches_per_update=3,style_sampling='balanced')
    with PPOTrainer(cfg) as p:
        p.train_update();p.save_checkpoint(tmp_path/'p.pt')
        expected=p.train_update();weights=copy.deepcopy(p.model.state_dict())
    with PPOTrainer.load_checkpoint(tmp_path/'p.pt') as p:
        assert p.train_update()==expected
        for name,value in weights.items():assert torch.equal(value,p.model.state_dict()[name])
        state=p.checkpoint_state();state['version']=3;del state['config']['style_sampling']
    with PPOTrainer.from_checkpoint_state(state) as p:assert p.config.style_sampling=='fixed'


def test_final_generation_can_preserve_all_trained_candidates_without_cloning():
    with PBTTrainer(PBTConfig(population_size=2),PPOConfig(channels=4,blocks=1,epochs=1)) as p:
        report=p.generation_step(evolve=False)
        assert report['evolution_skipped'] and report['evolution']==report['selection_attempts']==[]
        assert all(member.revision==0 for member in p.members)
