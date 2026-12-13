"""Optional, log-only interpretation of implicit draws. Never reads engine output."""

import numpy as np


def normalize(arrays):
    offsets, decks, meta, tape = arrays
    m = meta.copy()
    allowed = np.ones(len(m), bool)
    allowed[offsets[1:] - 1] = False
    implicit, triples = [], {}
    for i in np.flatnonzero(allowed & (m[:, 12] == 3) & (m[:, 16] + m[:, 17] < 70)):
        start, size = m[i, 18:20]
        a = tape[start : start + size]
        # An explicit nine-terminals abort needs no interpretation.
        if a[-1, 0] == 85:
            continue
        discards = a[(a[:, 0] < 37) | (a[:, 0] == 71)]
        winds = (
            len(discards) == 4
            and m[i, 16] == 4
            and 27 <= discards[0, 3] <= 30
            and np.all(discards[:, 3] == discards[0, 3])
        )
        reaches = a[a[:, 0] == 72, 1]
        four = len(set(reaches)) == 4
        if winds or four:
            # The final reach_accepted can be missing before an immediate abort.
            # Require a declaration, an exact 1000 debit at that seat only,
            # the same dealer/round, honba increment and a matching stick count.
            seat = int(a[-1, 1])
            after = m[i, 8:12].copy()
            after[seat] -= 1000
            if (
                size >= 2
                and a[-2, 0] == 72
                and a[-2, 1] == seat
                and np.array_equal(after, m[i + 1, 4:8])
                and np.array_equal(m[i, :2], m[i + 1, :2])
                and m[i + 1, 2] == m[i, 2] + 1
                and m[i + 1, 3] == m[i, 3] + len(reaches)
                and after.sum() + 1000 * m[i + 1, 3] == 100000
            ):
                m[i, 8:12] = after
                implicit.append(i)
            continue
        if m[i, 17] == 4:
            continue
        # Early zero-payment draw on a discard after excluding the other aborts.
        # Three claims are hypotheses: each MUST be independently legal in replay.
        # A declaration discard claimed for ron does not establish riichi.
        if size >= 2 and a[-2, 0] == 72:
            reaches = reaches[:-1]
        after = m[i, 4:8] - 1000 * np.bincount(reaches, minlength=4)
        if (
            (a[-1, 0] < 37 or a[-1, 0] == 71)
            and np.array_equal(after, m[i, 8:12])
            and np.array_equal(m[i, :2], m[i + 1, :2])
            and m[i + 1, 2] == m[i, 2] + 1
            and m[i + 1, 3] == m[i, 3] + len(reaches)
            and np.array_equal(after, m[i + 1, 4:8])
        ):
            target = int(a[-1, 1])
            triples[i] = [74, 15 ^ (1 << target), 255, target]
    if triples:
        idx = list(triples)
        tape = np.insert(tape, m[idx, 18] + m[idx, 19], list(triples.values()), axis=0)
        m[idx, 19] += 1
        m[:, 18] = np.cumsum(m[:, 19]) - m[:, 19]
    affected = np.searchsorted(offsets, [*implicit, *triples], side="right") - 1
    stats = dict(
        implied_sticks=len(implicit),
        inferred_triple_ron=len(triples),
        affected_games=len(set(affected)),
    )
    return (offsets, decks, m, tape), stats
