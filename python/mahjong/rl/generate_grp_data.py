"""Generate genuine self-play match histories for GRP FUNCTIONAL validation.

This uses a random-initialized small frozen policy, not human/expert logs.
"""

import argparse
import json
from pathlib import Path

from .grp import make_record
from .ppo import PPOConfig, PPOTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches', type=int, default=8)
    parser.add_argument('--seed', type=int, default=200000)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--three-player', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = PPOConfig(seed=args.seed, channels=8, blocks=1, matches_per_update=args.matches,
                    num_workers=args.num_workers, three_player=args.three_player)
    with PPOTrainer(cfg) as trainer:
        _, summaries = trainer.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        for summary in summaries:
            stream.write(json.dumps(make_record(summary))+'\n')
    print(json.dumps({'matches': len(summaries), 'source': 'actual self_play, random-initialized policy',
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
