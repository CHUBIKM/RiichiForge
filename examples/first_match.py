"""Run a four-player hanchan with the native extension and no model."""

import argparse
import random

import riichiforge as mj


def play(seed=42, rules="mahjong_soul"):
    rng = random.Random(seed)
    match = mj.MatchEngine(seed=seed, rules=rules)
    game = match.game
    hands = 0
    while not match.finished:
        if game.phase == mj.Phase.DISCARD:
            legal = game.legal_turn_actions()
            wins = [a for a in legal if a.kind == mj.TurnActionKind.TSUMO]
            action = wins[0] if wins else rng.choice(legal)
            if not game.apply_turn_action(game.current_player, action):
                raise RuntimeError("turn rejected")
        elif game.phase == mj.Phase.REACTION:
            # Each player answers the same event before any claim is resolved.
            replies = []
            for seat in range(game.player_count):
                legal = game.legal_reactions(seat)
                if legal:
                    wins = [a for a in legal if a.kind == mj.ReactionKind.RON]
                    replies.append(wins[0] if wins else rng.choice(legal))
            if not game.resolve_reactions(replies):
                raise RuntimeError("reactions rejected")
        else:
            hands += 1
            if not match.advance(rng.getrandbits(64)):
                raise RuntimeError("round transition rejected")
    return hands, match.settlement()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rules", choices=("mahjong_soul", "mahjax_red_4p"), default="mahjong_soul"
    )
    args = parser.parse_args()
    hands, result = play(args.seed, args.rules)
    print(
        f"hands={hands} points={result['raw_points']} ranks={[r + 1 for r in result['placements']]}"
    )
