from types import SimpleNamespace
import numpy as np
import pytest

import mahjong_core as core
from mahjong.rl.baselines import ShantenUkeirePolicy
from mahjong.rl.env import MatchEnv
from mahjong.rl.pbt_trainer import PBTConfig,PBTTrainer
from mahjong.rl.ppo import PPOConfig
from mahjong.rl.policy_pool import evaluate_fixed_references


def test_exact_discard_analysis_buffers_and_baseline_choice():
    env=MatchEnv(18)
    decision=env.next_decision()
    assert decision.analysis.shape == (34,2)
    out=np.empty((34,2),dtype=np.float32)
    assert env.match.game.get_discard_analysis(out,decision.seat) is out
    np.testing.assert_array_equal(out,decision.analysis)
    baseline=ShantenUkeirePolicy()
    action=baseline.choose(decision)
    kinds=decision.candidates[:,:12].argmax(1)
    selected=decision.candidates[action,12:46].argmax()
    eligible=[i for i,k in enumerate(kinds) if k in (0,1)]
    best_shanten=min(out[decision.candidates[i,12:46].argmax(),0] for i in eligible)
    assert out[selected,0] == best_shanten
    assert out[selected,1] == max(out[decision.candidates[i,12:46].argmax(),1]
                               for i in eligible if out[decision.candidates[i,12:46].argmax(),0] == best_shanten)
    with pytest.raises(ValueError):
        env.match.game.get_discard_analysis(np.zeros((34,2),dtype=np.float64),0)


def test_rule_baseline_finishes_and_declines_calls():
    policy=ShantenUkeirePolicy()
    env=MatchEnv(999123)
    decisions=0
    while (decision:=env.next_decision()) is not None:
        selected=policy.choose(decision)
        kinds=decision.candidates[:,:12].argmax(1)
        if 7 in kinds:
            assert kinds[selected] == 7
        env.step(selected)
        decisions+=1
    assert env.done and decisions>0
    assert len(env.summary()['settlement']['placements']) == 4


def test_discard_analysis_rejects_unsafe_buffers_and_hides_other_hands():
    env=MatchEnv(18)
    decision=env.next_decision()
    readonly=np.empty((34,2),dtype=np.float32)
    readonly.setflags(write=False)
    unaligned=np.ndarray((34,2),dtype=np.float32,buffer=bytearray(273),offset=1)
    for bad in (readonly,unaligned,np.empty((2,34),dtype=np.float32),
                np.empty((34,4),dtype=np.float32)[:,::2]):
        with pytest.raises(ValueError):
            env.match.game.get_discard_analysis(bad,decision.seat)
    out=np.empty((34,2),dtype=np.float32)
    with pytest.raises((ValueError,IndexError)):
        env.match.game.get_discard_analysis(out,4)
    env.match.game.get_discard_analysis(out,(decision.seat+1)%4)
    np.testing.assert_array_equal(out[:,0],99)
    np.testing.assert_array_equal(out[:,1],0)


def test_fixed_reference_panel_and_training_config_are_supported():
    cfg=PBTConfig(population_size=2,selection_mode='fixed_references',fixed_heuristic_training=True)
    with PBTTrainer(cfg,PPOConfig(channels=4,blocks=1,epochs=1,num_workers=2,matches_per_update=2)) as population:
        report=population.generation_step()
        assert report['selection']['matches'] == 16
        for row in report['training']:
            assert 'fixed_shanten_ukeire_v1' in row['matches'][0]['opponent_pool']
