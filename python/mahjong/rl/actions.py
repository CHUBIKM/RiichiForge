"""Lossless candidate ordering: choose an index, execute the original engine object."""

import numpy as np
import mahjong_core as core

CANDIDATE_DIM = 47


def candidate_features(actions, pending_tile=None) -> np.ndarray:
    features = np.zeros((len(actions), CANDIDATE_DIM), dtype=np.float32)
    for row, action in enumerate(actions):
        if isinstance(action, core.TurnAction):
            kind = int(action.kind)
            tile = action.tile.type
            red = action.tile.red
        elif isinstance(action, core.Reaction):
            kind = 7 + int(action.kind)
            tile = (action.chi_start if action.kind == core.ReactionKind.CHI
                    else pending_tile.type if pending_tile is not None else 255)
            red = action.use_red or (pending_tile is not None and pending_tile.red)
        else:
            raise TypeError("actions must be native TurnAction or Reaction objects")
        features[row, kind] = 1
        if tile < 34:
            features[row, 12 + tile] = 1
        features[row, -1] = red
    return features


def winning_candidates(actions):
    """Baseline: always accept an engine-legal win. No inferred rank exception."""
    return [a for a in actions if
            (isinstance(a, core.TurnAction) and a.kind == core.TurnActionKind.TSUMO) or
            (isinstance(a, core.Reaction) and a.kind == core.ReactionKind.RON)]
