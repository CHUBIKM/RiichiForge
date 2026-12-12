"""Frozen public baselines. Shanten baseline is offensive, not a strong bot."""

import numpy as np


class ShantenUkeirePolicy:
    name = 'fixed_shanten_ukeire_v1'

    def choose(self, decision, generator=None):
        features = decision.candidates
        kinds = features[:,:12].argmax(1)
        # Reaction: decline calls; legal wins are forced by MatchEnv.
        passes = np.flatnonzero(kinds == 7)
        if len(passes):
            return int(passes[0])
        # Kita is enabled only for three-player rules; no Chi/Pon/Kan otherwise.
        kita = np.flatnonzero(kinds == 5)
        if len(kita):
            return int(kita[0])
        discards = np.flatnonzero((kinds == 0)|(kinds == 1))
        if not len(discards) or decision.analysis is None:
            raise ValueError('exact public shanten/ukeire and discard candidates required')
        def key(index):
            tile = int(features[index,12:46].argmax())
            shanten,ukeire = decision.analysis[tile]
            if shanten == 99:
                raise ValueError('invalid public discard analysis')
            return (float(shanten),-float(ukeire),-int(kinds[index] == 1),float(features[index,-1]),tile,int(index))
        return int(min(discards,key=key))


class UniformLegalPolicy:
    name = 'fixed_uniform_legal_v1'

    def choose(self,decision,generator=None):
        if generator is None:
            raise ValueError('uniform baseline requires an explicit generator')
        import torch
        return int(torch.randint(len(decision.candidates),(1,),generator=generator))
