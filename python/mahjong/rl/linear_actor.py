"""Deployable public policy for MatchEnv and direct public seat observations."""

import mahjong_core as core
import mahjong_linear as native

from .linear import load_policy


def code(tile):
    return 34 + tile.type // 9 if tile.red else tile.type


def public_view(info, passed):
    """Translate observe_info() to the same actor contract as the MJAI adapter."""
    seat = info["seat"]
    if info["player_count"] != 4:
        raise ValueError("four-player actor")
    players = [None] * 4
    for p, player in enumerate(info["players"]):
        absolute = (seat + p) % 4
        river = player["river"]
        declaration = next((j for j, (_, reach, _) in enumerate(river) if reach), -1)
        melds = [(int(m.kind), m.tile, m.open, m.red_count) for m in player["melds"]]
        players[absolute] = dict(
            points=player["points"],
            riichi=player["riichi"],
            ippatsu=player["ippatsu_active"],
            reach_index=declaration,
            safe=list(passed[absolute]),
            melds=melds,
            river=[(code(t), called) for t, _, called in river],
        )
    tile = info["pending_tile"]
    return dict(
        seat=seat,
        hand=[code(t) for t in info["concealed"]],
        pending=None if tile is None else code(tile),
        players=players,
        dealer=(seat + info["dealer_relative"]) % 4,
        round_wind=info["round_wind"],
        remaining=info["live_remaining"],
        indicators=[code(t) for t in info["dora_indicators"]],
    )


def option(action):
    if isinstance(action, core.TurnAction):
        return int(action.kind), code(action.tile) if action.tile.type < 34 else -1
    return 7 + int(action.kind), action.chi_start if action.kind == core.ReactionKind.CHI else -1


class LinearActor:
    """Call observe once at every non-forced table decision, for all seats.

    MatchEnv forces sole legal actions and wins. The public history tracker
    records passed tiles even on turns where a different seat makes a choice.
    Use a separate instance per table and call reset() at the start of a match.
    """

    def __init__(self, path):
        self.weights = load_policy(path)
        self.reset()

    def reset(self):
        self.hand = None
        self.lengths = [0] * 4
        self.passed = [set() for _ in range(4)]

    def observe(self, hand_number, info):
        if hand_number != self.hand:
            self.reset()
            self.hand = hand_number
        if info["player_count"] != 4:
            raise ValueError("expected a four-seat public view")
        for relative, source in enumerate(info["players"]):
            player = (relative + info["seat"]) % 4
            river = source["river"]
            for tile, _, _ in river[self.lengths[player] :]:
                for p, other in enumerate(info["players"]):
                    if other["riichi"]:
                        self.passed[(info["seat"] + p) % 4].add(tile.type)
            self.lengths[player] = len(river)

    def choose(self, decision, info):
        if decision.seat != info["seat"]:
            raise ValueError("must choose from own seat")
        self.observe(decision.hand_number, info)
        actions = [option(x) for x in decision.actions]
        selected = native.choose_public(public_view(info, self.passed), actions, self.weights)
        return actions.index(selected)
