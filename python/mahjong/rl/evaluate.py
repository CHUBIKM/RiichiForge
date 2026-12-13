"""Deterministic greedy learner vs seeded, fixed uniform-legal opponents."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .env import MatchEnv
from .inference import StyleInference
from .ppo import PPOTrainer
from .public_policy import load_public_policy
from .style_rerank import DEFAULT_PROFILE, STYLES


@torch.inference_mode()
def _evaluate_staged(trainer, seeds):
    """Reproduce the red_4p decision windows used for public device policies."""
    import riichiforge as rf

    cfg = trainer.config
    if cfg.three_player or not cfg.lookahead:
        raise ValueError("staged policies require four players and lookahead")
    model = trainer.public_model
    device = next(model.parameters()).device
    style = torch.tensor([cfg.style], dtype=torch.float32, device=device)
    rows = []
    previous = model.training
    model.eval()
    try:
        with rf.make("mahjax_red_4p") as env:
            for i, seed in enumerate(seeds):
                seat, dealer = i % 4, (i // 4) % 4
                rng = np.random.default_rng(seed)
                obs, info = env.reset(seed=int(seed), dealer=np.array([dealer], np.int32))
                decisions = 0
                while True:
                    legal = np.flatnonzero(info["legal_action_mask"][0])
                    if not len(legal):
                        raise RuntimeError("empty active mask")
                    if len(legal) == 1 or 73 in legal or 74 in legal:
                        action = 73 if 73 in legal else 74 if 74 in legal else legal[0]
                    elif obs["current_player"][0] != seat:
                        action = rng.choice(legal)
                    else:
                        features = env.policy_inputs()

                        def get(key):
                            return torch.from_numpy(features[key]).to(device)

                        output = model(
                            get("observation"),
                            style,
                            get("candidates"),
                            get("mask"),
                            get("context"),
                            compute_aux=False,
                        )
                        slot = int(output["candidate_logits"][0].argmax().item())
                        action = features["action_ids"][0, slot]
                        decisions += 1
                    obs, _, done, truncated, info = env.step(np.array([action], np.int64))
                    if truncated[0]:
                        raise RuntimeError(f"invalid staged match ({info['error'][0]})")
                    if done[0]:
                        break
                points = info["scores"][0].tolist()
                ranks = info["ranks"][0].tolist()
                scores = [(x - 25000) // 100 for x in points]
                rows.append(
                    dict(
                        seed=int(seed),
                        initial_dealer=dealer,
                        learner_seat=seat,
                        hands=int(info["hands"][0]),
                        learner_decisions=decisions,
                        learner_rank=ranks[seat] + 1,
                        learner_score_tenths=scores[seat],
                        settlement=dict(
                            raw_points=points, placements=ranks, score_tenths=scores, oka=0
                        ),
                    )
                )
    finally:
        model.train(previous)
    return dict(
        rules="mahjax_red_4p",
        actions="staged-87",
        matches=len(rows),
        evaluation_seeds=seeds,
        learner="greedy checkpoint policy",
        opponents="seeded uniform legal actions, forced legal wins",
        mean_rank=float(np.mean([x["learner_rank"] for x in rows])),
        mean_score_tenths=float(np.mean([x["learner_score_tenths"] for x in rows])),
        playing_strength_established=False,
        results=rows,
    )


def evaluate(trainer, seeds, *, inference=None):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    rules = getattr(trainer, "rules", "mahjong_soul")
    if rules == "mahjax_red_4p":
        if inference is not None:
            raise ValueError("reranking is not supported for staged actions")
        return _evaluate_staged(trainer, seeds)
    if rules != "mahjong_soul":
        raise ValueError("unknown policy rules")
    cfg = trainer.config
    count = 3 if cfg.three_player else 4
    observation_version = getattr(trainer.public_model, 'observation_version', 1)
    public_safety = getattr(trainer.public_model, 'requires_public_safety', False)
    if inference is not None:
        observation_version, public_safety = 2, True
    observation_options = {}
    if observation_version != 1 or public_safety:
        observation_options = dict(observation_version=observation_version, public_safety=public_safety)
    results = []
    mode = trainer.public_model.training
    trainer.public_model.eval()
    try:
        for i, seed in enumerate(seeds):
            learner = i % count
            rng = np.random.default_rng(seed)
            rerank_counts = [[0, 0] for _ in range(3)]
            closed_gate_rejections = 0
            # Cross learner/dealer positions rather than always making learner
            # the initial dealer (which would bias tie-breaking and evaluation).
            env = MatchEnv(seed=seed, three_player=cfg.three_player, dealer=(i // count) % count,
                           lookahead=cfg.lookahead, max_hands=cfg.max_hands, **observation_options)
            while (decision := env.next_decision()) is not None:
                if decision.seat != learner:
                    action = int(rng.integers(len(decision.actions)))
                elif inference is not None:
                    selection = inference.select(env.match.game, decision)
                    action = selection.action
                    if selection.stage is not None:
                        counts = rerank_counts[selection.stage]
                        counts[0] += 1
                        counts[1] += action != selection.original
                        closed_gate_rejections += selection.closed_gate_rejected
                else:
                    with torch.inference_mode():
                        output = trainer.public_model(
                            torch.from_numpy(decision.observation).unsqueeze(0),
                            torch.tensor([cfg.style], dtype=torch.float32),
                            torch.from_numpy(decision.candidates).unsqueeze(0),
                            torch.ones((1, len(decision.actions)), dtype=torch.bool),
                            torch.from_numpy(decision.context).unsqueeze(0))
                        action = int(output['candidate_logits'].argmax(-1).item())
                env.step(action)
            summary = env.summary()
            summary['learner_seat'] = learner
            summary['learner_rank'] = summary['settlement']['placements'][learner] + 1
            summary['learner_score_tenths'] = summary['settlement']['score_tenths'][learner]
            if inference is not None:
                summary['reranking'] = {
                    'by_threat': {
                        threat: {'decisions': seen, 'changes': changed}
                        for threat, (seen, changed) in zip(('riichi','open','closed'), rerank_counts)
                    },
                    'closed_gate_rejections': closed_gate_rejections,
                }
            results.append(summary)
    finally:
        trainer.public_model.train(mode)
    result = {'rules':rules,'actions':'native-candidates','opponents': 'seeded uniform legal actions, forced legal wins',
            'learner': 'greedy checkpoint policy', 'evaluation_seeds': seeds,
            'matches': len(results), 'mean_rank': float(np.mean([r['learner_rank'] for r in results])),
            'mean_score_tenths': float(np.mean([r['learner_score_tenths'] for r in results])),
            'playing_strength_established': False, 'results': results}
    if inference is not None:
        result['reranking'] = {'profile':DEFAULT_PROFILE, 'style':inference.style, 'mode':inference.mode}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--public-policy', type=Path)
    source.add_argument('--table-plan', type=Path, help='frozen actors, table rosters and paired wall schedule')
    parser.add_argument('--shard', type=int, help='shard index in --table-plan')
    parser.add_argument('--measure-latency', action='store_true', help='record CPU action timing for a table shard')
    parser.add_argument('--risk-dir', type=Path, help='directory containing the frozen public risk head and calibration')
    parser.add_argument('--style', choices=STYLES, help='style for public risk reranking')
    parser.add_argument('--matches', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.table_plan is not None:
        if args.shard is None or any(value is not None for value in (
                args.risk_dir,args.style,args.matches,args.seed,args.output)):
            parser.error('--table-plan takes --shard and optional --measure-latency')
        from .evaluate_style import evaluate_shard
        evaluate_shard(args.table_plan,args.shard,measure_latency=args.measure_latency)
        return
    if args.shard is not None or args.measure_latency:
        parser.error('--shard and --measure-latency require --table-plan')
    if args.output is None:
        parser.error('provide --output when evaluating a single checkpoint or public policy')
    if args.matches is None:
        args.matches = 4
    if args.seed is None:
        args.seed = 100000
    if args.matches < 1 or not 0 <= args.seed < 2**64 - args.matches:
        parser.error('invalid match count or seed range')
    if (args.risk_dir is not None and args.public_policy is None) or (
            args.style is not None and args.risk_dir is None):
        parser.error('--risk-dir requires --public-policy and --style requires --risk-dir')
    inference = None
    if args.public_policy:
        torch.set_num_threads(1)
        if args.risk_dir is None:
            model, artifact = load_public_policy(args.public_policy)
        else:
            try:
                inference, artifact = StyleInference.load(args.public_policy, args.risk_dir, style=args.style)
            except ValueError as error:
                parser.error(str(error))
            model = inference.actor.model
        trainer = SimpleNamespace(public_model=model,config=SimpleNamespace(**artifact['config']),
                                  rules=artifact['environment']['rules'],
                                  updates=artifact['training_updates'])
    else:
        trainer = PPOTrainer.load_checkpoint(args.checkpoint)
    result = evaluate(trainer, range(args.seed, args.seed + args.matches), inference=inference)
    result['checkpoint'] = str(args.public_policy or args.checkpoint)
    result['training_updates'] = trainer.updates
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'results'}))


if __name__ == '__main__':
    main()
