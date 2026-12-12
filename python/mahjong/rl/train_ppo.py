"""Finite, resumable minimal PPO training on complete native half-games.

python -m mahjong.rl.train_ppo --updates 2 --output artifacts/my_ppo_run
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from .ppo import PPOConfig, PPOTrainer
from .public_policy import save_public_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', type=int, default=2, help='additional complete PPO updates')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--channels', type=int)
    parser.add_argument('--blocks', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--minibatch-size', type=int)
    parser.add_argument('--tile-head-lr', type=float)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--gae-lambda', type=float)
    parser.add_argument('--value-coef', type=float)
    parser.add_argument('--entropy-coef', type=float)
    parser.add_argument('--target-kl', type=float)
    parser.add_argument('--matches-per-update', type=int)
    parser.add_argument('--three-player', action='store_true', default=None)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--envs-per-worker', type=int)
    parser.add_argument('--worker-timeout', type=float)
    parser.add_argument('--grp-checkpoint')
    parser.add_argument('--grp-scale', type=float)
    parser.add_argument('--oracle-anneal-updates', type=int)
    parser.add_argument('--style', type=float, nargs=3)
    parser.add_argument('--style-reward-scale', type=float)
    parser.add_argument('--style-sampling',choices=('fixed','balanced'))
    parser.add_argument('--fp32-projection', action='store_true', default=None)
    parser.add_argument('--cuda-tables', action='store_true', default=None)
    parser.add_argument('--cuda-tail-graphs', type=int)
    parser.add_argument('--cuda-pipeline', type=int,help='overlap independent host/GPU table groups')
    parser.add_argument('--cuda-table-threads', type=int, help='use 384-byte frames and parallel native tables')
    parser.add_argument('--cuda-update-graph',action='store_true',default=None)
    parser.add_argument('--cuda-tensor-core', action='store_true', default=None,
                        help='fixed-style 64-channel fused FP16 convolutions with FP32 accumulation')
    parser.add_argument('--cuda-graph', action='store_true', default=None)
    parser.add_argument('--cuda-lookahead', action='store_true', default=None)
    parser.add_argument('--no-lookahead', action='store_true', default=None)
    parser.add_argument('--no-verify-behavior-prob', action='store_true', default=None)
    parser.add_argument('--device', type=str)
    parser.add_argument('--amp-dtype', choices=('none', 'fp16', 'bf16', 'auto'))
    parser.add_argument('--compile-backbone', action='store_true', default=None)
    parser.add_argument('--global-critic', action='store_true', default=None)
    parser.add_argument('--compact-match-logs', action='store_true', help='write all hand records without indentation')
    parser.add_argument('--snapshot-every', type=int, default=0,
                        help='save periodic public policy snapshots every N updates (0 disables)')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('--updates must be positive')
    overrides = {name: getattr(args, name) for name in
                 ('seed', 'channels', 'blocks', 'epochs', 'minibatch_size', 'tile_head_lr', 'learning_rate', 'gae_lambda',
                  'value_coef', 'entropy_coef', 'target_kl', 'matches_per_update', 'three_player',
                  'num_workers', 'envs_per_worker', 'worker_timeout',
                  'grp_checkpoint', 'grp_scale', 'oracle_anneal_updates', 'style', 'style_reward_scale','style_sampling',
                  'device', 'amp_dtype', 'compile_backbone', 'global_critic', 'cuda_lookahead', 'cuda_graph', 'cuda_tensor_core', 'cuda_update_graph', 'cuda_table_threads', 'cuda_pipeline', 'cuda_tail_graphs', 'cuda_tables', 'fp32_projection')
                 if getattr(args, name) is not None}
    if args.no_lookahead:
        overrides['lookahead'] = False
    if args.no_verify_behavior_prob:
        overrides['verify_behavior_prob'] = False
    if args.resume:
        if overrides:
            parser.error('resume uses the saved configuration; omit training configuration overrides')
        trainer = PPOTrainer.load_checkpoint(args.resume)
    else:
        trainer = PPOTrainer(PPOConfig(**overrides))
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'config.json'
    config = asdict(trainer.config)
    if config_path.exists():
        saved = asdict(PPOConfig(**json.loads(config_path.read_text())))
        if json.loads(json.dumps(saved)) != json.loads(json.dumps(config)):
            parser.error('output directory contains a different configuration')
    if (args.output / 'latest.pt').exists() and not args.resume:
        parser.error('output already has a checkpoint; use --resume or a new directory')
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    # Match the validated Slurm recipe for the new native tables path,
    # including when a checkpoint is resumed through this CLI directly.
    previous = None
    try:
        if trainer.config.cuda_tables:
            previous = (torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
                        torch.backends.cuda.matmul.allow_tf32)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        for _ in range(args.updates):
            start = time.perf_counter()
            metrics, summaries = trainer.train_update()
            metrics['elapsed_seconds'] = time.perf_counter() - start
            if trainer.config.cuda_tables:
                metrics['cuda_graph_decisions'] = trainer.graph_decisions
                metrics['cuda_graph_shapes'] = len(trainer._rollout_graphs)
                metrics['cudnn_tf32'] = torch.backends.cudnn.allow_tf32
                metrics['matmul_tf32'] = torch.backends.cuda.matmul.allow_tf32
            metrics['hands'] = sum(s['hands'] for s in summaries)
            metrics['native_transitions'] = sum(s['transitions'] for s in summaries)
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
            (args.output / f'matches_{trainer.updates:04d}.json').write_text(json.dumps(summaries, indent=None if args.compact_match_logs else 2) + '\n')
            trainer.save_checkpoint(args.output / 'latest.pt')
            save_public_policy(trainer, args.output / 'public_policy.pt')
            if args.snapshot_every > 0 and trainer.updates % args.snapshot_every == 0:
                save_public_policy(trainer, args.output / 'snapshots' / f'public_policy_u{trainer.updates:04d}.pt')
            print(json.dumps(metrics), flush=True)
    finally:
        if previous is not None:
            (torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
             torch.backends.cuda.matmul.allow_tf32) = previous
        trainer.close()


if __name__ == '__main__':
    main()
