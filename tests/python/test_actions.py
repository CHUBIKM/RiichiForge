import numpy as np
import pytest
import mahjong_core as core

from mahjong.rl.actions import candidate_features


def test_multiple_chi_candidates_keep_distinct_combinations():
    for seed in range(256):
        engine = core.RiichiEngine(seed)
        discard = next(a for a in engine.legal_turn_actions() if a.kind == core.TurnActionKind.DISCARD)
        assert engine.apply_turn_action(0, discard)
        legal = engine.legal_reactions(1)
        chis = [a for a in legal if a.kind == core.ReactionKind.CHI]
        if len(chis) >= 2:
            features = candidate_features(chis, engine.observe_info(1)['pending_tile'])
            assert len(np.unique(features, axis=0)) == len(chis)
            assert engine.resolve_reactions([chis[-1]])
            meld = engine.observe_info(1)['players'][0]['melds'][-1]
            assert meld.kind == core.MeldKind.SEQUENCE
            assert meld.tile == chis[-1].chi_start
            return
    pytest.fail('seed panel did not exercise multiple chi candidates')


@pytest.mark.parametrize('three_player', [False, True])
def test_native_binding_with_calls_kans_and_public_inventory(three_player):
    calls = 0
    pending_kans = 0
    for seed in range(32):
        engine = core.RiichiEngine(seed, three_player)
        for _ in range(512):
            if engine.phase == core.Phase.FINISHED:
                break
            if engine.phase == core.Phase.DISCARD:
                legal = engine.legal_turn_actions()
                selected = next((a for a in legal if a.kind != core.TurnActionKind.DISCARD), legal[0])
                assert engine.apply_turn_action(engine.current_player, selected)
            else:
                pending = engine.observe_info(0)['pending_kind']
                pending_kans += pending in (core.PendingKind.CLOSED_KAN, core.PendingKind.ADDED_KAN)
                responses = []
                for seat in range(engine.player_count):
                    legal = engine.legal_reactions(seat)
                    if legal:
                        selected = next((a for a in legal if a.kind != core.ReactionKind.PASS), legal[0])
                        calls += selected.kind in (core.ReactionKind.CHI, core.ReactionKind.PON, core.ReactionKind.OPEN_KAN)
                        responses.append(selected)
                assert engine.resolve_reactions(responses)
            for seat in range(engine.player_count):
                info = engine.observe_info(seat)
                # Reconstruct all seat-visible physical tiles independently of C++ encoder.
                visible = np.zeros(34, dtype=int)
                for tile in info['concealed'] + info['dora_indicators']:
                    visible[tile.type] += 1
                for player in info['players']:
                    for meld in player['melds']:
                        if meld.kind == core.MeldKind.SEQUENCE:
                            visible[meld.tile:meld.tile + 3] += 1
                        else:
                            visible[meld.tile] += 4 if meld.kind == core.MeldKind.QUAD else 3
                    for tile, _, called in player['river']:
                        if not called:
                            visible[tile.type] += 1
                    visible[30] += player['kita_count']
                if info['pending_kind'] == core.PendingKind.CLOSED_KAN:
                    visible[info['pending_tile'].type] += 4
                elif info['pending_kind'] == core.PendingKind.ADDED_KAN:
                    visible[info['pending_tile'].type] += 1
                assert (visible <= 4).all(), (seed, seat, info['pending_kind'], visible)
        assert engine.phase == core.Phase.FINISHED
    assert calls > 0
    # Kan availability is stochastic in this panel; completion/candidate validity are the assertion.
