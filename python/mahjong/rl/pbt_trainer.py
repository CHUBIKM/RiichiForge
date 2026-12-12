"""Synchronous PBT with frozen public opponents and explicit diversity heuristic.

No PSRO meta-solver is claimed. Evaluation matrices use the documented multiplayer
one-versus-clones protocol. Checkpoints are complete generation transactions.
"""

from dataclasses import asdict, dataclass, replace
import copy
import math
import os
from pathlib import Path

import numpy as np
import torch

from .env import hand_seed
from .grp import load_grp_bundle
from .policy_pool import (FrozenPolicy, evaluate_pool, evaluate_fixed_references,
                          evaluate_ablation_references, paired_rank_gate)
from .baselines import ShantenUkeirePolicy
from .ppo import PPOConfig, PPOTrainer
from .public_policy import save_public_policy
from .rewards import STYLE_PRESETS


@dataclass(frozen=True)
class PBTConfig:
    population_size: int = 16
    updates_per_generation: int = 1
    replacement_fraction: float = .25
    mutation_sigma: float = .1
    diversity_weight: float = .05
    selection_seed_count: int = 1
    holdout_seed_count: int = 1
    seed: int = 0
    selection_seed: int = 80000000
    holdout_seed: int = 90000000
    style_min: float = .1
    style_max: float = 3.
    learning_rate_min: float = 1e-5
    learning_rate_max: float = 1e-3
    selection_mode: str = 'pool'
    fixed_heuristic_training: bool = False
    style_selection: str = 'global'
    selection_rule: str = 'legacy'
    replacement_gate_quantile: float = .1

    def __post_init__(self):
        if self.selection_mode not in ('pool','fixed_references','ablation_references'):
            raise ValueError('invalid selection mode')
        if self.style_selection not in ('global','niche') or self.selection_rule not in ('legacy','robust'):
            raise ValueError('invalid style or development selection rule')
        if self.selection_rule=='robust' and self.selection_mode!='ablation_references':
            raise ValueError('robust selection requires matched ablation reference panels')
        if self.selection_mode=='ablation_references' and self.selection_seed_count<2:
            raise ValueError('ablation reference panels require at least two wall seeds')
        if self.style_selection=='niche' and self.population_size<6:
            raise ValueError('fixed style niches require at least two members per preset')
        if not math.isfinite(self.replacement_gate_quantile) or not 0<self.replacement_gate_quantile<.5:
            raise ValueError('invalid replacement stability quantile')
        if self.population_size < 2:
            raise ValueError('population requires at least two members')
        for name in ('population_size','updates_per_generation','selection_seed_count','holdout_seed_count'):
            value = getattr(self,name)
            if not isinstance(value,int) or isinstance(value,bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('seed','selection_seed','holdout_seed'):
            value = getattr(self,name)
            if not isinstance(value,int) or not 0 <= value < 2**63:
                raise ValueError(f'{name} must be in [0,2**63)')
        if self.selection_seed == self.holdout_seed:
            raise ValueError('selection and holdout seed namespaces must differ')
        if not math.isfinite(self.replacement_fraction) or not 0 < self.replacement_fraction <= .5:
            raise ValueError('replacement fraction must be in (0,.5]')
        for name in ('mutation_sigma','diversity_weight'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for low,high in ((self.style_min,self.style_max),(self.learning_rate_min,self.learning_rate_max)):
            if not math.isfinite(low) or not math.isfinite(high) or not 0 < low < high:
                raise ValueError('invalid mutation bounds')


@dataclass
class PopulationMember:
    name: str
    initial_style: str
    trainer: PPOTrainer
    torch_rng: torch.Tensor
    revision: int = 0
    lifetime_updates: int = 0


class PBTTrainer:
    def __init__(self, config: PBTConfig, ppo_config: PPOConfig):
        self.config = config
        self.ppo_config = ppo_config
        self.generation = 0
        self.rng = np.random.default_rng(config.seed)
        self.members = []
        self.history = []
        self.training_seeds = set()
        self.selection_seeds = set()
        self.last_report = None
        self.last_selection_attempts = []
        self._busy = False
        with torch.random.fork_rng(devices=[]):
            for i in range(config.population_size):
                role = tuple(STYLE_PRESETS)[i % len(STYLE_PRESETS)]
                cfg = replace(ppo_config,seed=(ppo_config.seed+9973*i) % (2**63),style=STYLE_PRESETS[role])
                trainer = PPOTrainer(cfg)
                self.members.append(PopulationMember(f'member_{i:03d}',role,trainer,torch.get_rng_state().clone()))
        self._validate_niches()

    def _validate_niches(self):
        if self.config.style_selection!='niche':
            return
        expected={role:sum(tuple(STYLE_PRESETS)[i%3]==role for i in range(self.config.population_size))
                  for role in STYLE_PRESETS}
        for role,count in expected.items():
            group=[m for m in self.members if m.initial_style==role]
            if len(group)!=count or any(tuple(m.trainer.config.style)!=STYLE_PRESETS[role] for m in group):
                raise ValueError('fixed niche membership or style anchor drift')

    def close(self):
        for member in self.members:
            member.trainer.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def snapshots(self):
        return [FrozenPolicy.from_trainer(m.name,m.trainer) for m in self.members]

    def _holdout_seeds(self):
        return [hand_seed(self.config.holdout_seed,i) for i in range(self.config.holdout_seed_count)]

    def _pretraining_seeds(self):
        seeds = set()
        for member in self.members:
            bundle = member.trainer.grp_bundle
            if bundle is not None:
                provenance = bundle.get('provenance',{})
                seeds.update(int(s) for key in ('train_groups','validation_groups') for s in provenance.get(key,[]))
        return seeds

    def exploit_explore(self, evaluation):
        if any(m.trainer._rollout_pending for m in self.members):
            raise RuntimeError('cannot evolve with pending on-policy samples')
        scores = {m.name:float(evaluation['members'][m.name]['fitness']) for m in self.members}
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError('fitness must be finite')
        self._validate_niches()
        order = sorted(self.members,key=lambda m:(-scores[m.name],m.name))
        count = max(1,int(len(order)*self.config.replacement_fraction))
        groups=[order]
        counts=[count]
        if self.config.style_selection=='niche':
            groups=[[m for m in order if m.initial_style==role] for role in STYLE_PRESETS]
            raw=np.array([len(group)*self.config.replacement_fraction for group in groups])
            counts=np.floor(raw).astype(int).tolist()
            # Largest-remainder allocation preserves the global attempt budget.
            priorities=sorted(range(3),key=lambda i:(-(raw[i]-counts[i]),(i-self.generation)%3))
            for i in priorities[:count-sum(counts)]:counts[i]+=1
            if any(c>len(g)//2 for c,g in zip(counts,groups)):
                raise ValueError('niche replacement would overwrite an elite')
        pairs=[(recipient,group[:amount]) for group,amount in zip(groups,counts) if amount
               for recipient in group[-amount:]]
        events = []
        attempts = []
        for recipient,elite in pairs:
            donor = elite[int(self.rng.integers(len(elite)))]
            gate={'accepted':True,'interpretation':'legacy replacement; no stability guard'}
            if self.config.selection_rule=='robust':
                gate=paired_rank_gate(evaluation['members'][donor.name]['wall_rank_scores'],
                                      evaluation['members'][recipient.name]['wall_rank_scores'],
                                      self.config.replacement_gate_quantile)
            attempts.append({'recipient':recipient.name,'donor':donor.name,
                             'niche':recipient.initial_style if self.config.style_selection=='niche' else None,
                             'gate':gate})
            if not gate['accepted']:
                continue
            old_cfg = recipient.trainer.config
            source = donor.trainer
            if self.config.style_selection=='niche':
                style=STYLE_PRESETS[recipient.initial_style]
            else:
                style = tuple(float(v) for v in np.clip(np.asarray(source.config.style)*
                              np.exp(self.rng.normal(0,self.config.mutation_sigma,3)),
                              self.config.style_min,self.config.style_max))
            lr = float(np.clip(source.config.learning_rate*math.exp(self.rng.normal(0,self.config.mutation_sigma)),
                               self.config.learning_rate_min,self.config.learning_rate_max))
            entropy = float(np.clip(max(source.config.entropy_coef,1e-4)*
                                   math.exp(self.rng.normal(0,self.config.mutation_sigma)),1e-4,.1))
            target = recipient.trainer
            target.close()
            target.model.load_state_dict(copy.deepcopy(source.model.state_dict()))
            # Deep-copy optimizer state so members never alias Adam moment tensors.
            target.optimizer.load_state_dict(copy.deepcopy(source.optimizer.state_dict()))
            target.config = replace(old_cfg,style=style,learning_rate=lr,entropy_coef=entropy)
            for group in target.optimizer.param_groups:
                group['lr'] = lr
            target.updates = source.updates  # synchronize inherited oracle schedule
            if source.grp_bundle is not None:
                target.grp_bundle,target.grp_model = load_grp_bundle(copy.deepcopy(source.grp_bundle),
                                                                     3 if old_cfg.three_player else 4)
            target.last_summaries = []
            recipient.revision += 1
            events.append({'generation':self.generation+1,'recipient':recipient.name,'donor':donor.name,
                           'recipient_revision':recipient.revision,'fitness':scores[recipient.name],
                           'donor_fitness':scores[donor.name],'old_style':list(old_cfg.style),
                           'style':list(style),'learning_rate':lr,'entropy_coef':entropy,
                           'optimizer_inherited':True,'rng_inherited':False,
                           'recipient_match_counter_preserved':target.matches})
        self.last_selection_attempts=attempts
        self._validate_niches()
        return events

    def generation_step(self,*,evolve=True):
        if not isinstance(evolve,bool):
            raise ValueError('evolve must be bool')
        if self._busy:
            raise RuntimeError('generation already in progress')
        rollback = copy.deepcopy(self.checkpoint_state())
        self._busy = True
        try:
            self._validate_niches()
            snapshots = self.snapshots()
            training = []
            with torch.random.fork_rng(devices=[]):
                for i,member in enumerate(self.members):
                    opponents = [p for j,p in enumerate(snapshots) if j != i]
                    if self.config.fixed_heuristic_training:
                        opponents = [p for peer in opponents for p in (peer,ShantenUkeirePolicy())]
                    torch.set_rng_state(member.torch_rng)
                    for _ in range(self.config.updates_per_generation):
                        metrics,summaries = member.trainer.train_update(opponents)
                        member.lifetime_updates += 1
                        new_seeds = {s['seed'] for s in summaries}
                        if new_seeds & (set(self._holdout_seeds()) | self.selection_seeds):
                            raise RuntimeError('training/selection/holdout seed overlap')
                        self.training_seeds.update(new_seeds)
                        training.append({'member':member.name,'style':list(member.trainer.config.style),
                                         'metrics':metrics,'matches':summaries})
                    member.torch_rng = torch.get_rng_state().clone()
                    # One member's process pool at a time: bounded worker count.
                    member.trainer.close()
            seeds = [hand_seed(self.config.selection_seed,self.generation*self.config.selection_seed_count+i)
                     for i in range(self.config.selection_seed_count)]
            if set(seeds) & (self.training_seeds | set(self._holdout_seeds()) | self._pretraining_seeds()):
                raise RuntimeError('selection seeds overlap training/holdout')
            if self.config.selection_mode=='ablation_references':
                evaluation=evaluate_ablation_references(self.snapshots(),seeds,self.config.diversity_weight,
                                                       self.config.selection_rule)
            else:
                evaluate = evaluate_fixed_references if self.config.selection_mode == 'fixed_references' else evaluate_pool
                evaluation = evaluate(self.snapshots(),seeds,self.config.diversity_weight)
            evaluation['purpose'] = 'selection; exposed to PBT'
            self.selection_seeds.update(seeds)
            if evolve:
                events = self.exploit_explore(evaluation)
            else:
                events=[];self.last_selection_attempts=[]
            self.generation += 1
            self.history.extend(events)
            report = {'generation':self.generation,'training':training,'selection':evaluation,
                      'evolution':events,'evolution_skipped':not evolve,'selection_attempts':copy.deepcopy(self.last_selection_attempts),
                      'post_evolution_styles':{m.name:list(m.trainer.config.style) for m in self.members}}
            self.last_report = report
            self._busy = False
            return report
        except BaseException:
            self.close()
            restored = type(self).from_checkpoint_state(rollback)
            self.__dict__.update(restored.__dict__)
            raise

    def evaluate_holdout(self):
        if self._busy:
            raise RuntimeError('cannot evaluate mid-generation')
        seeds = self._holdout_seeds()
        if set(seeds) & (self.training_seeds | self.selection_seeds | self._pretraining_seeds()):
            raise RuntimeError('holdout seeds overlap exposed training/selection')
        result = evaluate_pool(self.snapshots(),seeds,self.config.diversity_weight)
        result['purpose'] = 'report only; never used for exploit/explore'
        return result

    def checkpoint_state(self):
        if self._busy:
            raise RuntimeError('checkpoint requires completed generation')
        return {'version':1,'pbt_config':asdict(self.config),'ppo_config':asdict(self.ppo_config),
                'generation':self.generation,'mutation_rng':copy.deepcopy(self.rng.bit_generator.state),
                'history':self.history,'training_seeds':sorted(self.training_seeds),
                'last_selection_attempts':copy.deepcopy(self.last_selection_attempts),
                'selection_seeds':sorted(self.selection_seeds),'last_report':self.last_report,
                'members':[{'name':m.name,'initial_style':m.initial_style,'revision':m.revision,
                            'lifetime_updates':m.lifetime_updates,'torch_rng':m.torch_rng,
                            'ppo':m.trainer.checkpoint_state(m.torch_rng)} for m in self.members]}

    def save_checkpoint(self,path):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_name(path.name+'.tmp')
        torch.save(self.checkpoint_state(),temporary)
        os.replace(temporary,path)

    @classmethod
    def from_checkpoint_state(cls,state):
        if state['version'] != 1:
            raise ValueError('incompatible PBT checkpoint')
        result = cls.__new__(cls)
        result.config = PBTConfig(**state['pbt_config'])
        result.ppo_config = PPOConfig(**state['ppo_config'])
        result.generation = state['generation']
        result.rng = np.random.default_rng()
        result.rng.bit_generator.state = state['mutation_rng']
        result.history = copy.deepcopy(state['history'])
        result.training_seeds = set(state['training_seeds'])
        result.selection_seeds = set(state['selection_seeds'])
        result.last_report = copy.deepcopy(state['last_report'])
        result.last_selection_attempts=copy.deepcopy(state.get('last_selection_attempts',[]))
        result._busy = False
        result.members = []
        with torch.random.fork_rng(devices=[]):
            for member in state['members']:
                trainer = PPOTrainer.from_checkpoint_state(member['ppo'])
                result.members.append(PopulationMember(member['name'],member['initial_style'],trainer,
                                                       member['torch_rng'].clone(),member['revision'],member['lifetime_updates']))
        if len(result.members) != result.config.population_size:
            raise ValueError('incomplete population checkpoint')
        result._validate_niches()
        return result

    @classmethod
    def load_checkpoint(cls,path):
        return cls.from_checkpoint_state(torch.load(path,map_location='cpu',weights_only=True))

    def export_pool(self,directory):
        if self._busy:
            raise RuntimeError('export requires completed generation')
        directory = Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        manifest = {'version':1,'generation':self.generation,'behavior_validated':False,'members':[],
                    'representative_selection':'nearest style gene; not a demonstrated play-style classification',
                    'representatives':{}}
        for member in self.members:
            path = directory/f'{member.name}.pt'
            save_public_policy(member.trainer,path)
            manifest['members'].append({'name':member.name,'file':path.name,
                                        'style':list(member.trainer.config.style),'revision':member.revision,
                                        'style_reward_scale':member.trainer.config.style_reward_scale,
                                        'initial_style':member.initial_style})
        for role,target in STYLE_PRESETS.items():
            if self.config.style_selection=='niche':
                replaced={row['recipient'] for row in self.last_report['evolution']} if self.last_report else set()
                candidates=[m for m in self.members if m.initial_style==role and m.name not in replaced]
                member=min(candidates,key=lambda m:(-self.last_report['selection']['members'][m.name]['fitness'],m.name)
                           if self.last_report else (0,m.name))
                manifest['representative_selection']='best development fitness within fixed niche; exclude newly replaced members'
            else:
                member = min(self.members,key=lambda m:float(np.linalg.norm(
                    np.log(np.asarray(m.trainer.config.style))-np.log(np.asarray(target)))))
            save_public_policy(member.trainer,directory/f'{role}.pt')
            manifest['representatives'][role] = {'member':member.name,'file':f'{role}.pt',
                                                 'actual_style':list(member.trainer.config.style),
                                                 'requested_style':list(target)}
        import json
        (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return manifest
