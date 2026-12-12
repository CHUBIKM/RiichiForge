"""Public frozen policies and seat-balanced one-versus-clones pool evaluation.

The directed matrix is a multiplayer evaluation protocol, not a two-player
zero-sum payoff matrix or a PSRO meta-solver.
"""

from dataclasses import dataclass
import copy

import numpy as np
import torch

from .env import MatchEnv
from .rewards import behavior_statistics, behavior_vector, validate_style


@dataclass
class FrozenPolicy:
    name: str
    model: torch.nn.Module
    style: tuple
    three_player: bool
    lookahead: bool
    max_hands: int

    @classmethod
    def from_trainer(cls, name, trainer):
        model = copy.deepcopy(trainer.public_model).cpu().eval().requires_grad_(False)
        cfg = trainer.config
        return cls(name, model, tuple(cfg.style), cfg.three_player, cfg.lookahead, cfg.max_hands)

    def choose(self, decision, generator=None):
        with torch.inference_mode():
            output = self.model(torch.from_numpy(decision.observation).unsqueeze(0),
                                torch.tensor([self.style],dtype=torch.float32),
                                torch.from_numpy(decision.candidates).unsqueeze(0),
                                torch.ones((1,len(decision.candidates)),dtype=torch.bool),
                                torch.from_numpy(decision.context).unsqueeze(0),
                                compute_aux=False, compute_value=False)
            logits = output['candidate_logits'][0]
            if generator is None:
                return int(logits.argmax())
            return int(torch.multinomial(logits.softmax(-1),1,generator=generator))


def diversity_fitness(rank_scores, behaviors, weight=.05):
    scores = np.asarray(rank_scores,dtype=np.float64)
    b = np.asarray(behaviors,dtype=np.float64)
    if scores.ndim != 1 or b.shape != (len(scores),4) or len(scores) == 0:
        raise ValueError('fitness requires scores[N] and behavior[N,4]')
    if not np.isfinite(scores).all() or not np.isfinite(b).all() or not np.isfinite(weight) or weight < 0:
        raise ValueError('fitness inputs must be finite; diversity weight nonnegative')
    # Fixed physical scales, never population-dependent standardization.
    normalized = b / np.array([1.,1.,13.,1.])
    if len(scores) == 1:
        diversity = np.zeros(1)
    else:
        distances = np.linalg.norm(normalized[:,None]-normalized[None,:],axis=-1)/2
        diversity = distances.sum(axis=1)/(len(scores)-1)
    return scores+weight*diversity,diversity


def _cell(learner, opponent, seeds):
    n = 3 if learner.three_player else 4
    results, seats = [], []
    for seed in seeds:
        # Every policy occupies EVERY seat for the same seed/dealer layout.
        for seat in range(n):
            rng = np.random.default_rng(int(seed))
            env = MatchEnv(seed=int(seed),dealer=0,three_player=learner.three_player,
                           lookahead=learner.lookahead,max_hands=learner.max_hands)
            while (decision := env.next_decision()) is not None:
                policy = learner if decision.seat == seat else opponent
                action = (int(rng.integers(len(decision.candidates))) if policy is None
                          else policy.choose(decision))
                env.step(action)
            summary = env.summary()
            rank = summary['settlement']['placements'][seat]
            summary.update({'learner':learner.name,'opponent':opponent.name if opponent else 'uniform_legal',
                            'learner_seat':seat,'rank_reward':1-2*rank/(n-1)})
            results.append(summary)
            seats.append(seat)
    return results,seats


def _summarize(results,seats):
    ranks = [r['settlement']['placements'][s] for r,s in zip(results,seats)]
    n = results[0]['player_count']
    behavior = behavior_statistics(results,seats)
    return {'matches':len(results),'rank_score':float(np.mean([1-2*r/(n-1) for r in ranks])),
            'mean_rank':float(np.mean(ranks)+1),'first_place_rate':float(np.mean(np.array(ranks)==0)),
            'mean_score_tenths':float(np.mean([r['settlement']['score_tenths'][s] for r,s in zip(results,seats)])),
            'behavior':behavior}


def evaluate_pool(policies, seeds, diversity_weight=.05, include_baseline=True):
    policies,seeds = list(policies),list(seeds)
    if len(policies) < 2 or len({p.name for p in policies}) != len(policies):
        raise ValueError('pool requires at least two uniquely named policies')
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**64 for s in seeds):
        raise ValueError('evaluation seeds must be nonempty, unique uint64 values')
    if len({(p.three_player,p.lookahead) for p in policies}) != 1:
        raise ValueError('pool policies must share rules and feature configuration')
    for policy in policies:
        validate_style(policy.style)
    size = len(policies)
    matrix = [[None]*size for _ in policies]
    counts = [[0]*size for _ in policies]
    cells,records,member_results,behaviors,rank_scores = {},[],{},[],[]
    for i,learner in enumerate(policies):
        pooled,pooled_seats = [],[]
        for j,opponent in enumerate(policies):
            if i == j:
                continue
            games,seats = _cell(learner,opponent,seeds)
            cell = _summarize(games,seats)
            cells[f'{learner.name}:{opponent.name}'] = cell
            matrix[i][j] = cell['rank_score']
            counts[i][j] = len(games)
            pooled.extend(games)
            pooled_seats.extend(seats)
            records.extend(games)
        summary = _summarize(pooled,pooled_seats)
        rank_scores.append(summary['rank_score'])
        behaviors.append(behavior_vector(summary['behavior']))
        if include_baseline:
            games,seats = _cell(learner,None,seeds)
            summary['fixed_opponent'] = _summarize(games,seats)
            records.extend(games)
        member_results[learner.name] = summary
    fitness,diversity = diversity_fitness(rank_scores,behaviors,diversity_weight)
    for i,policy in enumerate(policies):
        member_results[policy.name]['fitness'] = float(fitness[i])
        member_results[policy.name]['diversity'] = float(diversity[i])
    return {'protocol':'directed one-vs-(N-1) clones; greedy public actors; every learner seat per seed',
            'policy_names':[p.name for p in policies],'seeds':seeds,
            'rank_score_matrix':matrix,'matrix_match_counts':counts,'diagonal':'not evaluated',
            'members':member_results,'cells':cells,'diversity_weight':diversity_weight,
            'behavior_scales':[1,1,13,1],'matches':len(records),'records':records,
            'playing_strength_established':False,'style_behavior_validated':False,
            'psro_meta_solver':False}


def evaluate_fixed_references(policies,seeds,diversity_weight=.05):
    """Scalable PBT development panel against two fixed, equally weighted baselines."""
    from .baselines import ShantenUkeirePolicy
    policies,seeds = list(policies),list(seeds)
    if len(policies) < 2 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('invalid fixed-reference panel')
    results,records,behaviors,scores = {},[],[],[]
    for policy in policies:
        all_games,all_seats,cells = [],[],{}
        for reference in (ShantenUkeirePolicy(),None):
            games,seats = _cell(policy,reference,seeds)
            cells[reference.name if reference else 'uniform_legal'] = _summarize(games,seats)
            all_games.extend(games)
            all_seats.extend(seats)
        summary = _summarize(all_games,all_seats)
        summary['fixed_references'] = cells
        results[policy.name] = summary
        scores.append(summary['rank_score'])
        behaviors.append(behavior_vector(summary['behavior']))
        records.extend(all_games)
    fitness,diversity = diversity_fitness(scores,behaviors,diversity_weight)
    for i,policy in enumerate(policies):
        results[policy.name].update(fitness=float(fitness[i]),diversity=float(diversity[i]))
    return {'protocol':'fixed shanten/ukeire and uniform references; equal weights; all learner seats',
            'policy_names':[p.name for p in policies],'seeds':seeds,'members':results,
            'matches':len(records),'records':records,'diversity_weight':diversity_weight,
            'behavior_scales':[1,1,13,1],'playing_strength_established':False,
            'style_behavior_validated':False,'psro_meta_solver':False}


def paired_rank_gate(donor_blocks, recipient_blocks, quantile=.1):
    """Engineering stability guard, not a calibrated multiple-testing procedure.

    Resample paired wall blocks, retaining every learner seat. For small panels
    enumerate the empirical bootstrap exactly; larger panels use fixed local RNG.
    Neither implementation consumes training or mutation random streams.
    """
    donor, recipient = np.asarray(donor_blocks, dtype=float), np.asarray(recipient_blocks, dtype=float)
    if donor.ndim != 1 or donor.shape != recipient.shape or len(donor) < 2:
        raise ValueError('paired rank guard requires at least two matched wall blocks')
    if not np.isfinite(donor).all() or not np.isfinite(recipient).all() or not 0 < quantile < .5:
        raise ValueError('invalid paired rank guard inputs')
    difference = donor-recipient
    n = len(difference)
    indices = (np.indices((n,)*n).reshape(n,-1).T if n <= 6
               else np.random.default_rng(0).integers(n,size=(4096,n)))
    lower = float(np.quantile(difference[indices].mean(1),quantile))
    return {'accepted':bool(lower > 1e-12), 'mean_rank_score_advantage':float(difference.mean()),
            'lower_bootstrap_quantile':lower, 'quantile':quantile, 'wall_blocks':n,
            'interpretation':'paired resampling stability guard; not a confirmatory significance test'}


def evaluate_ablation_references(policies,seeds,diversity_weight=.05,selection_rule='robust'):
    """Equal-cost shadow panels isolate changes to development selection.

    Every member plays every rule seed and the first uniform seed, regardless of
    the selection rule. Legacy selection uses first-rule + uniform; robust uses
    all rule seeds. Unused observations remain exposed development diagnostics.
    """
    from .baselines import ShantenUkeirePolicy
    policies,seeds = list(policies),list(seeds)
    if (len(policies)<2 or len({p.name for p in policies})!=len(policies) or len(seeds)<2
            or len(set(seeds))!=len(seeds) or any(not 0<=s<2**64 for s in seeds)
            or selection_rule not in ('legacy','robust')):
        raise ValueError('invalid matched ablation reference panel')
    if len({(p.three_player,p.lookahead,p.max_hands) for p in policies})!=1:
        raise ValueError('ablation policies must share rules and feature configuration')
    members,rule_scores,legacy_scores,rule_behaviors,legacy_behaviors={},[],[],[],[]
    all_records=[]
    for policy in policies:
        validate_style(policy.style)
        games,seats=_cell(policy,ShantenUkeirePolicy(),seeds)
        random_games,random_seats=_cell(policy,None,seeds[:1])
        n=3 if policy.three_player else 4
        rule=_summarize(games,seats)
        legacy=_summarize(games[:n]+random_games,seats[:n]+random_seats)
        wall_scores=[_summarize(games[i*n:(i+1)*n],seats[i*n:(i+1)*n])['rank_score']
                     for i in range(len(seeds))]
        selected=copy.deepcopy(rule if selection_rule=='robust' else legacy)
        selected.update(rule_panel=rule,legacy_panel=legacy,wall_rank_scores=wall_scores,
                        uniform_panel=_summarize(random_games,random_seats))
        members[policy.name]=selected
        rule_scores.append(rule['rank_score']);legacy_scores.append(legacy['rank_score'])
        rule_behaviors.append(behavior_vector(rule['behavior']))
        legacy_behaviors.append(behavior_vector(legacy['behavior']))
        all_records.extend(games+random_games)
    rf,rd=diversity_fitness(rule_scores,rule_behaviors,diversity_weight)
    lf,ld=diversity_fitness(legacy_scores,legacy_behaviors,diversity_weight)
    for i,policy in enumerate(policies):
        members[policy.name].update(fitness=float(rf[i] if selection_rule=='robust' else lf[i]),
                                   diversity=float(rd[i] if selection_rule=='robust' else ld[i]),
                                   robust_fitness=float(rf[i]),legacy_fitness=float(lf[i]))
    names=[p.name for p in policies]
    def winner(values):return names[min(range(len(names)),key=lambda i:(-values[i],names[i]))]
    blocks=np.array([members[name]['wall_rank_scores'] for name in names])
    robust_winner=winner(rf)
    loo=[winner(np.delete(blocks,i,axis=1).mean(1)+diversity_weight*rd) for i in range(len(seeds))]
    diagnostics={'legacy_winner':winner(lf),'robust_winner':robust_winner,
                 'single_rule_seed_winners':[winner(blocks[:,i]+diversity_weight*rd) for i in range(len(seeds))],
                 'leave_one_rule_seed_out_winners':loo,
                 'robust_winner_leave_one_out_agreement':sum(w==robust_winner for w in loo)/len(loo),
                 'rule_seed_rank_score_sd_mean':float(blocks.std(axis=1,ddof=1).mean()),
                 'note':'within-panel sensitivity diagnostics; diversity held at its full-rule-panel value'}
    return {'protocol':'matched shadow panel: all rule seeds plus first uniform seed; every learner seat',
            'selection_rule':selection_rule,'policy_names':names,'seeds':seeds,'members':members,
            'matches':len(all_records),'records':all_records,'diversity_weight':diversity_weight,
            'selection_diagnostics':diagnostics,'playing_strength_established':False,
            'style_behavior_validated':False,'psro_meta_solver':False}
