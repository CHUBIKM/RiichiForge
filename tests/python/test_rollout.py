import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('rollout', Path(__file__).parents[2] / 'examples' / 'rollout.py')
rollout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rollout)


@pytest.mark.parametrize('three_player', [False, True])
def test_policy_can_finish_legal_hands(three_player):
    result = rollout.run(hands=2, seed=74, three_player=three_player)
    assert len(result['results']) == 2
    assert result['model_decisions'] > 0
    assert not result['trained']
    assert all(r['reason'] != 'EndReason.NONE' for r in result['results'])
