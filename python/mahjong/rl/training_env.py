"""Privileged training inputs. Public MatchEnv and PolicyNetwork do not import this."""

import numpy as np
import mahjong_training

ORACLE_VERSION = 1


def read_oracle(env, seat, out=None):
    if env.done or env._active is None or env._active.seat != seat:
        raise RuntimeError('oracle is only available for the active training decision')
    if out is None:
        out = np.empty((16, 34), dtype=np.float32)
    return mahjong_training.get_oracle_matrix(env.match.game, out, seat)
