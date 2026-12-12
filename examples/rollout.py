"""Finite inference smoke run, not training or a playing-strength evaluation.

PYTHONPATH=python:build-python .venv/bin/python examples/rollout.py --hands 4
"""

import argparse
import json

import numpy as np
import torch
import mahjong_core as core

from mahjong.rl.actions import candidate_features, winning_candidates
from mahjong.rl.models import PolicyNetwork


def run(hands=4, seed=0, three_player=False, lookahead=False):
    if hands < 1:
        raise ValueError("hands must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = PolicyNetwork(channels=16, blocks=2).eval()
    obs = np.empty((34, 64), dtype=np.float32)
    style = torch.tensor([[1.0, 1.0, 1.0]])
    decisions = 0
    results = []

    def choose(engine, seat, actions):
        nonlocal decisions
        if not actions:
            raise RuntimeError("no legal candidate at a decision")
        wins = winning_candidates(actions)
        if wins:
            return wins[0]
        engine.get_obs_matrix(obs, seat, lookahead)
        info = engine.observe_info(seat)
        candidates = torch.from_numpy(candidate_features(actions, info["pending_tile"])).unsqueeze(0)
        with torch.inference_mode():
            out = model(torch.from_numpy(obs.T).unsqueeze(0), style, candidates,
                        torch.ones((1, len(actions)), dtype=torch.bool))
        decisions += 1
        return actions[int(out["candidate_logits"].argmax(-1).item())]

    for hand in range(hands):
        engine = core.RiichiEngine(seed + hand, three_player)
        for _ in range(512):
            if engine.phase == core.Phase.FINISHED:
                break
            if engine.phase == core.Phase.DISCARD:
                selected = choose(engine, engine.current_player, engine.legal_turn_actions())
                if not engine.apply_turn_action(engine.current_player, selected):
                    raise RuntimeError("engine rejected a legal turn action")
            else:
                # Collect all seats' responses before resolving the simultaneous event.
                responses = []
                for seat in range(engine.player_count):
                    legal = engine.legal_reactions(seat)
                    if legal:
                        responses.append(choose(engine, seat, legal))
                if not engine.resolve_reactions(responses):
                    raise RuntimeError("engine rejected legal reactions")
        if engine.phase != core.Phase.FINISHED:
            raise RuntimeError("hand exceeded 512 transitions")
        result = engine.result()
        results.append({"seed": seed + hand, "reason": str(result["reason"]),
                        "point_deltas": result["point_deltas"]})
    return {"hands": hands, "model_decisions": decisions, "trained": False,
            "lookahead": lookahead, "three_player": three_player, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--three-player", action="store_true")
    parser.add_argument("--lookahead", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.hands, args.seed, args.three_player, args.lookahead), indent=2))
