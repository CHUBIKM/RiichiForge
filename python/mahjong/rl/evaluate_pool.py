"""Evaluate an exported PUBLIC policy pool, without PPO/GRP/oracle checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from .env import hand_seed
from .policy_pool import FrozenPolicy,evaluate_pool
from .public_policy import load_public_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=90123456)
    parser.add_argument('--seed-count',type=int,default=1)
    parser.add_argument('--diversity-weight',type=float,default=.05)
    args = parser.parse_args()
    if args.seed_count < 1 or not 0 <= args.seed < 2**63:
        parser.error('invalid seed count or namespace')
    torch.set_num_threads(1)
    manifest = json.loads((args.pool/'manifest.json').read_text())
    policies = []
    for entry in manifest['members']:
        model,artifact = load_public_policy(args.pool/entry['file'],expected_rules='mahjong_soul')
        cfg = artifact['config']
        policies.append(FrozenPolicy(entry['name'],model,tuple(cfg['style']),cfg['three_player'],
                                     cfg['lookahead'],cfg['max_hands']))
    result = evaluate_pool(policies,[hand_seed(args.seed,i) for i in range(args.seed_count)],args.diversity_weight)
    result['purpose'] = 'standalone public-pool engineering evaluation; not a PBT selection call'
    result['source_pool'] = str(args.pool)
    result['source_generation'] = manifest['generation']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'matches':result['matches'],'source_generation':manifest['generation'],
                      'style_behavior_validated':False}))


if __name__ == '__main__':
    main()
