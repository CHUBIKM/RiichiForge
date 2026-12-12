import numpy as np
import pytest
import torch
import mahjong_core as core

from mahjong.rl.actions import candidate_features
from mahjong.rl.models import CANDIDATE_DIM, PolicyNetwork, masked_logits


def test_masked_policy_has_finite_gradients_and_style_effect():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    model = PolicyNetwork(channels=16, blocks=2)
    obs = torch.randn(2, 64, 34)
    style = torch.tensor([[1., 0., 0.], [0., 1., 0.]], requires_grad=True)
    candidates = torch.randn(2, 4, CANDIDATE_DIM)
    mask = torch.tensor([[True, False, True, False], [False, True, True, True]])
    out = model(obs, style, candidates, mask)
    assert out['discard'].shape == (2, 34)
    assert out['value'].shape == (2,)
    for head in ('riichi', 'chow', 'pong', 'kong'):
        assert out[head].shape == (2, 4, 2)
    dist = torch.distributions.Categorical(logits=out['candidate_logits'])
    assert (dist.probs[~mask] == 0).all()
    loss = -dist.log_prob(torch.tensor([0, 1])).mean() + out['value'].square().mean()
    loss.backward()
    assert style.grad is not None and style.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        a = model(obs[:1], style[:1], candidates[:1], mask[:1])['candidate_logits']
        b = model(obs[:1], style[1:], candidates[:1], mask[:1])['candidate_logits']
    assert not torch.equal(a[mask[:1]], b[mask[:1]])


def test_empty_masks_and_wrong_input_layout_rejected():
    with pytest.raises(ValueError):
        masked_logits(torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError):
        masked_logits(torch.zeros(1, 3), torch.ones(1, 3))
    with pytest.raises(ValueError):
        PolicyNetwork(channels=8, blocks=1)(torch.zeros(1, 34, 64), torch.zeros(1, 3),
                                          torch.zeros(1, 1, CANDIDATE_DIM), torch.ones(1, 1, dtype=torch.bool))


def test_full_50_block_configuration_and_candidate_permutation():
    torch.manual_seed(7)
    model = PolicyNetwork(channels=8).eval()
    assert len(model.backbone.blocks) == 50
    obs = torch.zeros(1, 64, 34)
    style = torch.ones(1, 3)
    candidates = torch.randn(1, 3, CANDIDATE_DIM)
    mask = torch.ones(1, 3, dtype=torch.bool)
    with torch.inference_mode():
        first = model(obs, style, candidates, mask)['candidate_logits']
        permuted = model(obs, style, candidates[:, [2, 0, 1]], mask)['candidate_logits']
    torch.testing.assert_close(permuted, first[:, [2, 0, 1]])


def test_red_discard_candidates_remain_distinct():
    found = False
    for seed in range(1024):
        engine = core.RiichiEngine(seed)
        actions = [a for a in engine.legal_turn_actions() if a.kind == core.TurnActionKind.DISCARD]
        features = candidate_features(actions)
        for i, a in enumerate(actions):
            for j, b in enumerate(actions[:i]):
                if a.tile.type == b.tile.type and a.tile.red != b.tile.red:
                    assert not np.array_equal(features[i], features[j])
                    assert features[i, -1] != features[j, -1]
                    found = True
        if found:
            break
    assert found


def test_pruned_heads_match_full_outputs_and_gradients():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    full = PolicyNetwork(channels=16, blocks=2)
    pruned = PolicyNetwork(channels=16, blocks=2)
    pruned.load_state_dict(full.state_dict())
    obs = torch.randn(4, 64, 34)
    style = torch.randn(4, 3)
    candidates = torch.randn(4, 6, CANDIDATE_DIM)
    mask = torch.tensor([[True, True, False, False, False, False],
                         [True, True, True, True, False, False],
                         [True, False, False, False, False, False],
                         [True, True, True, True, True, True]])
    context = torch.randn(4, 16)
    out_full = full(obs, style, candidates, mask, context)
    out_ppo = pruned(obs, style, candidates, mask, context, compute_aux=False)
    assert set(out_ppo.keys()) == {'candidate_logits', 'value'}
    torch.testing.assert_close(out_ppo['candidate_logits'], out_full['candidate_logits'], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_ppo['value'], out_full['value'], atol=0.0, rtol=0.0)
    loss_full = out_full['candidate_logits'][mask].mean() + out_full['value'].square().mean()
    loss_ppo = out_ppo['candidate_logits'][mask].mean() + out_ppo['value'].square().mean()
    loss_full.backward()
    loss_ppo.backward()
    for (name, p_full), (_, p_pruned) in zip(full.named_parameters(), pruned.named_parameters()):
        if p_full.grad is None:
            assert p_pruned.grad is None, name
        else:
            torch.testing.assert_close(p_pruned.grad, p_full.grad, atol=0.0, rtol=0.0)
    with torch.inference_mode():
        out_greedy = pruned(obs, style, candidates, mask, context, compute_aux=False, compute_value=False)
    assert set(out_greedy.keys()) == {'candidate_logits'}
    torch.testing.assert_close(out_greedy['candidate_logits'], out_full['candidate_logits'], atol=0.0, rtol=0.0)
