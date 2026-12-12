"""Run finite synchronous PBT generations and export public pool checkpoints."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from .pbt_trainer import PBTConfig,PBTTrainer
from .ppo import PPOConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations',type=int,default=1,help='additional generations')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    for name in ('population-size','updates-per-generation','selection-seed-count','holdout-seed-count',
                 'seed','channels','blocks','epochs','minibatch-size','matches-per-update',
                 'num-workers','oracle-anneal-updates'):
        parser.add_argument('--'+name,type=int)
    parser.add_argument('--style-reward-scale',type=float)
    parser.add_argument('--style-sampling',choices=('fixed','balanced'))
    parser.add_argument('--diversity-weight',type=float)
    parser.add_argument('--selection-mode',choices=('pool','fixed_references','ablation_references'))
    parser.add_argument('--selection-rule',choices=('legacy','robust'))
    parser.add_argument('--style-selection',choices=('global','niche'))
    parser.add_argument('--replacement-gate-quantile',type=float)
    parser.add_argument('--fixed-heuristic-training',action='store_true',default=None)
    parser.add_argument('--three-player',action='store_true',default=None)
    parser.add_argument('--grp-checkpoint')
    parser.add_argument('--skip-holdout',action='store_true')
    args = parser.parse_args()
    if args.generations < 1:
        parser.error('generations must be positive')
    pbt_fields = ('population_size','updates_per_generation','selection_seed_count','holdout_seed_count','seed','diversity_weight',
                  'selection_mode','selection_rule','style_selection','replacement_gate_quantile','fixed_heuristic_training')
    ppo_fields = ('seed','channels','blocks','epochs','minibatch_size','matches_per_update',
                  'num_workers','oracle_anneal_updates','style_reward_scale','three_player','grp_checkpoint','style_sampling')
    pbt_args = {key:getattr(args,key) for key in pbt_fields if getattr(args,key) is not None}
    ppo_args = {key:getattr(args,key) for key in ppo_fields if getattr(args,key) is not None}
    if args.resume:
        if pbt_args or ppo_args:
            parser.error('resume uses saved configuration; omit configuration overrides')
        population = PBTTrainer.load_checkpoint(args.resume)
    else:
        ppo_args.setdefault('style_reward_scale',.1)
        population = PBTTrainer(PBTConfig(**pbt_args),PPOConfig(**ppo_args))
    args.output.mkdir(parents=True,exist_ok=True)
    config = {'pbt':asdict(population.config),'ppo':asdict(population.ppo_config)}
    config_file = args.output/'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        parser.error('output directory contains a different configuration')
    if (args.output/'latest.pt').exists() and not args.resume:
        parser.error('output already has a checkpoint; use resume or a new directory')
    config_file.write_text(json.dumps(config,indent=2)+'\n')
    with population:
        for _ in range(args.generations):
            start = time.perf_counter()
            report = population.generation_step()
            population.save_checkpoint(args.output/'latest.pt')
            (args.output/f'generation_{population.generation:04d}.json').write_text(json.dumps(report,indent=2)+'\n')
            population.export_pool(args.output/'pool')
            metrics = {'generation':population.generation,'seconds':time.perf_counter()-start,
                       'training_matches':sum(len(r['matches']) for r in report['training']),
                       'training_decisions':sum(r['metrics']['rollout_decisions'] for r in report['training']),
                       'selection_matches':report['selection']['matches'],'replacements':len(report['evolution'])}
            with (args.output/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics),flush=True)
        if not args.skip_holdout:
            result = population.evaluate_holdout()
            (args.output/f'holdout_{population.generation:04d}.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({'holdout_matches':result['matches'],'style_behavior_validated':False}),flush=True)


if __name__ == '__main__':
    main()
