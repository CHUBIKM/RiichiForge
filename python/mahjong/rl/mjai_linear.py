"""Public-only projection for the optional libriichi MJAI log arena.

libriichi's referee provides a full log. Project it *before* calling the actor:
do not forward starting hands, draw identities, metadata, Q values or seeds.
Own inventory and legal choices come from the referee's seat-specific state.
"""

import json

import mahjong_linear as native

TILES = tuple(f"{n}{s}" for s in "mps" for n in range(1, 10)) + tuple("ESWNPFC") + ("5mr", "5pr", "5sr")
CODE = {name: n for n, name in enumerate(TILES)}


def normal(code):
    return code if code < 34 else 4 + 9 * (code - 34)


def inventory(state):
    counts = list(state.tehai)
    red = []
    for suit, held in enumerate(state.akas_in_hand):
        if held:
            counts[4 + 9 * suit] -= 1
            red.append(34 + suit)
    return [i for i, n in enumerate(counts) for _ in range(n)] + red


def project(events, seat, hand, pending=None):
    start = events[0]
    if start["type"] != "start_kyoku":
        raise ValueError("missing start_kyoku")
    players = [
        dict(points=p, riichi=False, reach_index=-1, ippatsu=False, safe=[], river=[], melds=[])
        for p in start["scores"]
    ]
    indicators = [CODE[start["dora_marker"]]]
    remaining = 70
    for event in events[1:]:
        kind = event["type"]
        if kind == "tsumo":
            remaining -= 1
        elif kind == "dora":
            indicators.append(CODE[event["dora_marker"]])
        elif kind in ("reach", "reach_accepted"):
            player = players[event["actor"]]
            if kind == "reach":
                player["riichi"] = True
                player["reach_index"] = len(player["river"])
            else:
                player["points"] -= 1000
                player["ippatsu"] = True
        elif kind == "dahai":
            tile = CODE[event["pai"]]
            players[event["actor"]]["river"].append([tile, False])
            players[event["actor"]]["ippatsu"] = False
            for player in players:
                if player["riichi"]:
                    player["safe"].append(tile)
        elif kind in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            for player in players:
                player["ippatsu"] = False
            melds = players[event["actor"]]["melds"]
            codes = [CODE[t] for t in event["consumed"]]
            if kind != "ankan":
                codes.append(CODE[event["pai"]])
            t = min(map(normal, codes))
            if kind == "kakan":
                melds.remove(next(m for m in melds if m[0] == 1 and m[1] == t))
            elif kind != "ankan":
                called = players[event["target"]]["river"][-1]
                if called != [CODE[event["pai"]], False]:
                    raise ValueError("called tile mismatch")
                called[1] = True
            melds.append(({"chi": 0, "pon": 1}.get(kind, 2), t, kind != "ankan", sum(c >= 34 for c in codes)))
        else:
            raise ValueError(f"unexpected event {kind}")
    return dict(
        seat=seat,
        hand=hand,
        pending=pending,
        players=players,
        remaining=remaining,
        dealer=start["oya"],
        round_wind=CODE[start["bakaze"]],
        indicators=indicators,
    )


def consume(hand, types):
    # Match Game::remove_tiles_of_type (normal copies first).
    pool = hand.copy()
    result = []
    for t in types:
        code = next(k for k in pool if normal(k) == t)
        pool.remove(code)
        result.append(TILES[code])
    return result


class LinearAgent:
    engine_type = "mjai-log"
    name = "SelfPlayLinear"

    def __init__(self, weights):
        self.weights = weights
        self.reach_discard = {}
        self.finals = {}
        self.decisions = 0

    def set_player_ids(self, ids):
        self.ids = list(ids)

    def start_game(self, idx):
        self.reach_discard.pop(idx, None)

    def end_kyoku(self, idx):
        if idx in self.reach_discard:
            raise RuntimeError("riichi discard not consumed")

    def end_game(self, idx, scores):
        if idx in self.finals:
            raise RuntimeError("duplicate settlement")
        self.finals[idx] = list(scores)

    def react_batch(self, games):
        return [json.dumps(self.act(g)) for g in games]

    def act(self, game):
        state, index = game.state, game.game_index
        actor = self.ids[index]
        if actor != state.player_id:
            raise RuntimeError("seat mismatch")
        cans = state.last_cans
        if cans.can_agari:
            return dict(type="hora", actor=actor, target=cans.target_actor)
        hand = inventory(state)
        if cans.can_discard:
            mask = state.encode_obs(2, False)[1]
            legal = [i for i in hand if mask[i]]
            options = []
            if cans.can_ankan:
                options.extend((3, CODE[t]) for t in state.ankan_candidates())
            if cans.can_kakan:
                options.extend((4, t) for t in set(hand) if TILES[normal(t)] in state.kakan_candidates())
            if cans.can_ryukyoku:
                options.append((6, -1))
            for t in dict.fromkeys(legal):
                options.append((0, t))
                if cans.can_riichi:
                    options.append((1, t))
            if index in self.reach_discard:
                kind, t = 0, self.reach_discard.pop(index)
                if t not in legal:
                    raise RuntimeError("illegal follow-up to reach")
            elif len(options) == 1:
                kind, t = options[0]
            else:
                view = project(json.loads(game.events_json), actor, hand)
                kind, t = native.choose_public(view, options, self.weights)
                self.decisions += 1
            if kind == 0:
                return dict(
                    type="dahai", actor=actor, pai=TILES[t], tsumogiri=TILES[t] == state.last_self_tsumo()
                )
            if kind == 1:
                self.reach_discard[index] = t
                return dict(type="reach", actor=actor)
            if kind == 3:
                return dict(type="ankan", actor=actor, consumed=consume(hand, [t] * 4))
            if kind == 4:
                base = normal(t)
                old = [TILES[base]] * 3
                if base in (4, 13, 22) and t < 34:
                    old[0] += "r"
                return dict(type="kakan", actor=actor, pai=TILES[t], consumed=old)
            if kind == 6:
                return dict(type="ryukyoku")
            raise RuntimeError("unsupported turn")
        if not (cans.can_pon or cans.can_daiminkan or cans.can_chi):
            return dict(type="none")
        tile = state.last_kawa_tile()
        base = normal(CODE[tile])
        options = [(7, -1)]
        if cans.can_daiminkan:
            options.append((11, base))
        if cans.can_pon:
            options.append((10, base))
        for delta, ok in enumerate((cans.can_chi_low, cans.can_chi_mid, cans.can_chi_high)):
            if ok:
                options.append((9, base - delta))
        view = project(json.loads(game.events_json), actor, hand, CODE[tile])
        kind, t = native.choose_public(view, options, self.weights)
        self.decisions += 1
        if kind == 7:
            return dict(type="none")
        types = [i for i in range(t, t + 3) if i != base] if kind == 9 else [base] * (3 if kind == 11 else 2)
        return dict(
            type={9: "chi", 10: "pon", 11: "daiminkan"}[kind],
            actor=actor,
            target=cans.target_actor,
            pai=tile,
            consumed=consume(hand, types),
        )
