import numpy as np
import pytest
import torch
from mahjong.rl.selection import paired_lcb_selection


def test_paired_wall_selection_removes_common_difficulty_and_is_replayable():
    panel=np.array([[1.8,2.8,1.9,2.9],[2,3,2.1,3.1],[2.2,3.2,2.3,3.3]])
    state=torch.get_rng_state().clone()
    selected=paired_lcb_selection(panel,['a','b','c'],seed=44)
    assert selected==paired_lcb_selection(panel,['a','b','c'],seed=44)
    assert selected['member']=='a' and selected['not_separated_from_selected']==['a']
    assert not selected['unique_best_certified']
    np.testing.assert_allclose([m['paired_lcb'] for m in selected['members'].values()],[.2,0,-.2],atol=1e-12)
    assert torch.equal(state,torch.get_rng_state())


def test_ties_are_retained_in_guard_set_and_stably_named():
    s=paired_lcb_selection(np.full((3,64),2.5),['c','a','b'])
    assert s['member']=='a' and len(s['not_separated_from_selected'])==3
    for bad in (np.ones((1,4)),np.full((2,4),np.nan),np.full((2,4),5)):
        with pytest.raises(ValueError):paired_lcb_selection(bad,['a','b'])
