"""Sequential decision adapter for native East-South matches.

All reaction choices are collected against the same engine state. Sole legal
moves and legal wins are environment-forced; no artificial policy log-prob is
recorded for them. Limits raise errors rather than manufacture terminal rewards.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import mahjong_core as core

from .actions import candidate_features, winning_candidates

MATCH_CONTEXT_DIM = 16
MATCH_CONTEXT_VERSION = 1
_MASK64 = (1 << 64) - 1


def hand_seed(seed: int, hand_number: int) -> int:
    """SplitMix64 schedule, independent of policy/Python random streams."""
    value = (seed + hand_number * 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


@dataclass(frozen=True)
class Decision:
    seat: int
    observation: np.ndarray  # owned float32 [64,34]
    candidates: np.ndarray  # owned float32 [A,47]
    context: np.ndarray  # float32 [16], public match information
    actions: tuple
    hand_number: int = 0  # number of completed hands; public GRP prefix index
    analysis: np.ndarray | None = None  # exact public discard shanten/ukeire [34,2]


class MatchEnv:
    def __init__(self, seed: int = 0, three_player: bool = False, dealer: int = 0,
                 lookahead: bool = True, max_hands: int = 256, max_transitions: int = 512,
                 observation_buffer=None, copy_observation: bool = True, analysis_buffer=None,
                 compute_analysis: bool = True, defer_lookahead: bool = False):
        if max_hands < 1 or max_transitions < 1:
            raise ValueError('limits must be positive')
        self.three_player = bool(three_player)
        self.player_count = 3 if three_player else 4
        self.lookahead = bool(lookahead)
        self.compute_analysis = bool(compute_analysis)
        self.defer_lookahead = defer_lookahead
        if defer_lookahead and (three_player or not lookahead or compute_analysis):
            raise ValueError("deferred lookahead is only for four-player batched self-play")
        self.max_hands = max_hands
        self.max_transitions = max_transitions
        self._out = (np.empty((34, 64), dtype=np.float32) if observation_buffer is None
                     else observation_buffer)
        self._copy_observation = copy_observation
        self._analysis = (None if not self.compute_analysis else
                          (np.empty((34, 2), dtype=np.float32) if analysis_buffer is None else analysis_buffer))
        self.match = core.MatchEngine(seed, three_player, dealer)
        self.reset(seed, dealer)

    def reset(self, seed: int, dealer: int = 0):
        if not isinstance(seed, Integral) or not 0 <= seed <= _MASK64:
            raise ValueError('seed must be uint64')
        if not 0 <= dealer < self.player_count:
            raise ValueError('invalid dealer')
        self.seed = int(seed)
        self.initial_dealer = int(dealer)
        self.match.reset(seed, dealer)
        self.hand_results = []
        self.transitions = 0
        self.forced_actions = 0
        self._hand_transitions = 0
        self._active = None
        self._reaction_queue = []
        self._responses = []
        self._reaction_open = False

    @property
    def done(self) -> bool:
        return self.match.finished

    def _transition(self):
        self.transitions += 1
        self._hand_transitions += 1
        if self._hand_transitions > self.max_transitions:
            raise RuntimeError('hand transition limit exceeded; episode is not terminal')

    def _make_decision(self, seat, actions):
        game = self.match.game
        if self.defer_lookahead:
            game.get_obs_matrix(self._out, seat, True, defer_lookahead=True)
        else:
            game.get_obs_matrix(self._out, seat, self.lookahead)
        if self.compute_analysis:
            game.get_discard_analysis(self._analysis, seat)
        info = game.observe_info(seat)
        context = np.array([
            self.match.round_index / 3, self.match.hand_index / 3,
            info['dealer_relative'] / 3, info['current_relative'] / 3,
            info['temporary_furiten'], info['riichi_furiten'],
            ((self.initial_dealer - seat) % self.player_count) / 3,
            self.three_player, info['honba'] / 10, info['riichi_sticks'] / 10,
            info['live_remaining'] / 70, game.phase == core.Phase.REACTION,
            self.match.round_index >= 2,
            info['players'][0]['riichi'], info['players'][0]['double_riichi'],
            info['players'][0]['ippatsu_active'],
        ], dtype=np.float32)
        observation = self._out.T.copy() if self._copy_observation else self._out.T
        analysis = (None if not self.compute_analysis else
                    (self._analysis.copy() if self._copy_observation else self._analysis))
        return Decision(seat, observation, candidate_features(actions, info['pending_tile']),
                        context, tuple(actions), len(self.hand_results), analysis)

    def next_decision(self):
        if self._active is not None:
            return self._active
        while not self.done:
            game = self.match.game
            if game.phase == core.Phase.FINISHED:
                result = game.result()
                info = game.observe_info(0)
                self.hand_results.append({
                    'round_index': self.match.round_index, 'hand_index': self.match.hand_index,
                    'reason': str(result['reason']), 'point_deltas': result['point_deltas'],
                    'winners': result['winners'], 'loser': result['loser'],
                    'win_han': result['win_han'], 'win_yakuman': result['win_yakuman'],
                    'riichi': [p['riichi'] for p in info['players']],
                    'dealer_continues': result['dealer_continues'],
                    'points': [p['points'] for p in info['players']],
                    'dealer': info['dealer_relative'], 'honba': info['honba'],
                    'riichi_sticks': info['riichi_sticks'],
                })
                if not self.match.advance(hand_seed(self.seed, len(self.hand_results))):
                    raise RuntimeError('native match refused completed hand')
                self._hand_transitions = 0
                if not self.done and len(self.hand_results) >= self.max_hands:
                    raise RuntimeError('match hand limit exceeded; episode is not terminal')
                continue
            if game.phase == core.Phase.DISCARD:
                legal = game.legal_turn_actions()
                if not legal:
                    raise RuntimeError('native engine supplied no turn actions')
                wins = winning_candidates(legal)
                if wins or len(legal) == 1:
                    action = wins[0] if wins else legal[0]
                    if not game.apply_turn_action(game.current_player, action):
                        raise RuntimeError('native engine rejected forced turn')
                    self.forced_actions += 1
                    self._transition()
                    continue
                self._active = self._make_decision(game.current_player, legal)
                return self._active
            if not self._reaction_open:
                self._reaction_queue = [(seat, game.legal_reactions(seat))
                                        for seat in range(self.player_count)]
                self._reaction_queue = [(s, a) for s, a in self._reaction_queue if a]
                self._responses = []
                self._reaction_open = True
            while self._reaction_queue:
                seat, legal = self._reaction_queue.pop(0)
                wins = winning_candidates(legal)
                if wins or len(legal) == 1:
                    self._responses.append(wins[0] if wins else legal[0])
                    self.forced_actions += 1
                    continue
                self._active = self._make_decision(seat, legal)
                return self._active
            if not game.resolve_reactions(self._responses):
                raise RuntimeError('native engine rejected collected reactions')
            self._reaction_open = False
            self._responses = []
            self._transition()
        return None

    def step(self, action_index: int):
        decision = self._active
        if decision is None:
            raise RuntimeError('call next_decision before step')
        if not isinstance(action_index, Integral) or not 0 <= action_index < len(decision.actions):
            raise ValueError('invalid candidate index')
        action = decision.actions[action_index]
        if self.match.game.phase == core.Phase.DISCARD:
            if not self.match.game.apply_turn_action(decision.seat, action):
                raise RuntimeError('native engine rejected selected turn')
            self._transition()
        else:
            self._responses.append(action)
        self._active = None

    def summary(self):
        if not self.done:
            raise RuntimeError('match is unfinished')
        return {'seed': self.seed, 'initial_dealer': self.initial_dealer,
                'player_count': self.player_count, 'hands': len(self.hand_results),
                'transitions': self.transitions, 'forced_actions': self.forced_actions,
                'hand_results': self.hand_results, 'settlement': self.match.settlement()}
