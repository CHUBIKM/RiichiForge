"""Post-training paired-wall reselection, with independent audit data kept separate."""
import numpy as np


def paired_lcb_selection(wall_placements,names,*,draws=4096,seed=0,quantile=.1):
    """Select one common actor by conservative rank advantage over its cohort.

    Input [candidate, wall] averages all prescribed styles and seats equally.
    The returned empirical bootstrap diagnostics are not calibrated simultaneous
    confidence guarantees or evidence of a uniquely best policy.
    """
    ranks=np.asarray(wall_placements,dtype=np.float64);names=list(names)
    if (ranks.ndim!=2 or ranks.shape[0]!=len(names) or len(names)<2 or ranks.shape[1]<2
            or len(set(names))!=len(names) or not np.isfinite(ranks).all()
            or (ranks<1).any() or (ranks>4).any() or not 0<quantile<.5
            or not isinstance(draws,int) or draws<100):
        raise ValueError('invalid matched-wall selection panel')
    score=2.5-ranks
    centered=score-score.mean(axis=0,keepdims=True)
    columns=np.random.default_rng(seed).integers(ranks.shape[1],size=(draws,ranks.shape[1]))
    means=centered[:,columns].mean(axis=2)
    lower=np.quantile(means,quantile,axis=1)
    chosen=min(range(len(names)),key=lambda i:(-lower[i],ranks[i].mean(),names[i]))
    relative=means[chosen][None,:]-means
    lower_relative=np.quantile(relative,quantile,axis=1)
    return {'member':names[chosen],'index':chosen,'wall_count':ranks.shape[1],
            'selection_rule':'maximum lower bootstrap rank-score advantage over same-wall candidate cohort; then mean placement, then name',
            'draws':draws,'quantile':quantile,'seed':seed,
            'members':{name:{'mean_placement':float(ranks[i].mean()),'paired_lcb':float(lower[i]),
                             'selected_advantage_lower_quantile':float(lower_relative[i])}
                       for i,name in enumerate(names)},
            'not_separated_from_selected':[name for i,name in enumerate(names) if lower_relative[i]<=1e-12],
            'unique_best_certified':False,
            'scope':'empirical paired-wall resampling diagnostic, not simultaneous significance or true ranking certification'}
