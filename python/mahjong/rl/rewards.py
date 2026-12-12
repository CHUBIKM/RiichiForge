"""Versioned style rewards and behavior counts from actual revealed results."""

import math
import numpy as np

STYLE_REWARD_VERSION = 1
STYLE_PRESETS = {'aggressive': (1.3, .7, 1.4), 'balanced': (1., 1., 1.),
                 'defensive': (.8, 1.5, .5)}


def validate_style(style):
    if len(style) != 3 or not all(math.isfinite(v) and v >= 0 for v in style):
        raise ValueError('style must contain three finite nonnegative weights')


def hand_signals(hand, seat):
    """Win/deal-in/normalized han, not a point-value proxy. Abortives count in denominator."""
    ordinary = hand['reason'] in ('EndReason.RON', 'EndReason.TSUMO')
    won = ordinary and seat in hand['winners']
    dealt_in = hand['reason'] == 'EndReason.RON' and hand['loser'] == seat
    effective_han = 0
    if won:
        if 'win_han' not in hand or 'win_yakuman' not in hand:
            raise ValueError('actual win scoring is required for style rewards')
        yakuman = hand['win_yakuman'][seat]
        effective_han = 13*yakuman if yakuman else hand['win_han'][seat]
        if effective_han <= 0:
            raise ValueError('winning hand has no recorded han/yakuman')
    return bool(won), bool(dealt_in), effective_han


def style_hand_rewards(summary, seat, style, scale):
    validate_style(style)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError('style reward scale must be finite and nonnegative')
    if scale == 0:
        return np.zeros(len(summary['hand_results']), dtype=np.float32)
    win, deal_in, han = style
    rewards = []
    for hand in summary['hand_results']:
        won, dealt, actual_han = hand_signals(hand, seat)
        rewards.append(scale*(win*won-deal_in*dealt+han*min(actual_han,13)/13))
    return np.asarray(rewards,dtype=np.float32)


def assign_style_rewards(trajectory, hand_rewards):
    """Credit each outcome to that player's most recent preceding decision.

    If that player made no controllable decision before an outcome, do not assign
    it to a future action. For gamma=1 this is undiscounted match style utility.
    """
    hand_numbers = [s.hand_number for s in trajectory]
    assigned = np.zeros(len(trajectory),dtype=np.float32)
    unassigned = 0.0
    for hand, reward in enumerate(hand_rewards):
        index = int(np.searchsorted(hand_numbers,hand,side='right'))-1
        if index >= 0:
            assigned[index] += reward
        else:
            unassigned += float(reward)
    return assigned, unassigned


def behavior_statistics(summaries, seats):
    if len(summaries) != len(seats):
        raise ValueError('one target seat is required per match')
    hands = wins = deal_ins = riichis = han_sum = 0
    for summary, seat in zip(summaries,seats):
        for hand in summary['hand_results']:
            won, dealt, han = hand_signals(hand,seat)
            hands += 1
            wins += won
            deal_ins += dealt
            han_sum += han
            if 'riichi' not in hand:
                raise ValueError('public riichi flags required for behavior evaluation')
            riichis += bool(hand['riichi'][seat])
    return {'hands':hands,'wins':wins,'deal_ins':deal_ins,'riichi_hands':riichis,
            'han_sum':han_sum,'hand_win_rate':wins/hands if hands else 0.,
            'deal_in_rate':deal_ins/hands if hands else 0.,
            'average_han_on_win':han_sum/wins if wins else None,
            'riichi_rate':riichis/hands if hands else 0.}


def behavior_vector(stats):
    # Missing conditional han is zero only for diversity calculation; report keeps None.
    return [stats['hand_win_rate'],stats['deal_in_rate'],
            stats['average_han_on_win'] or 0.,stats['riichi_rate']]
