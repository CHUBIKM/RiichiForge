#pragma once
#include "device/mahjax.cuh"

namespace riichi {
// A diagnostic view, never passed to the policy. Units are hundreds of points.
inline void snapshot(const MahjaxLane &l, int *v) {
    const auto &g = l.match.game();
    unsigned mask[3];
    l.mask(mask);
    for (int i = 0; i < 3; ++i)
        v[i] = int(mask[i]);
    v[3] = l.seat;
    v[5] = g.dealer();
    v[6] = l.match.round_index() * 4 + l.match.hand_index();
    v[7] = g.honba();
    v[8] = g.riichi_sticks();
    v[9] = g.wall().live_tiles_remaining();
    for (int i = 14; i <= 18; ++i)
        v[i] = 0;
    for (auto t : g.player(l.seat).concealed) {
        int a = tile_code(t);
        v[14 + a / 10] += 1 << (3 * (a % 10));
    }
    for (int p = 0; p < 4; ++p) {
        const auto &s = g.player(p);
        v[10 + p] = s.points / 100;
        bool pending = (l.declaring && l.seat == p) || (g.declaring_riichi() && g.current_player() == p);
        v[18] |= (s.riichi | (pending << 4) | (s.double_riichi << 8) | (s.ippatsu_active << 12)) << p;
    }
    for (int i = 0; i < 5; ++i)
        v[19 + i] = i < g.wall().visible_dora_count() ? tile_code(g.wall().dora_indicator(i)) : -1;
}

inline int pick(const MahjaxLane &l, unsigned seed, int lane) {
    if (lane % 4) {
        for (int id : {73, 74, 72, 77}) {
            int i = l.index(id);
            if (i >= 0 && (id != 77 || lane % 4 == 2))
                return i;
        }
    }
    return random_ordinal(seed, lane, l.decisions) % l.count();
}

// On mismatch save the first divergent pre-action state, never force
// an illegal move or copy any reference state into the running game.
inline void compare_match(MahjaxLane &l, const signed char *walls, int capacity, int length, const int *trace,
                          const int *final, int *out, bool expert) {
    int *v = out + 2;
    out[0] = out[1] = -1;
    for (int t = 0; t < length; ++t) {
        if (l.match.finished() || l.error) {
            out[0] = t;
            out[1] = 24;
            return;
        }
        const int *ref = trace + 24 * t;
        snapshot(l, v);
        v[4] = expert ? ref[4] : l.ids[pick(l, l.seed, l.job)];
        for (int j = 0; j < 24; ++j) {
            if (v[j] != ref[j]) {
                out[0] = t;
                out[1] = j;
                return;
            }
        }
        l.choose(l.index(v[4]), false, walls, capacity);
    }
    if (l.error || !l.match.finished()) {
        out[0] = length;
        out[1] = 25;
        return;
    }
    for (int p = 0; p < 4; ++p) {
        v[10 + p] = l.match.game().player(p).points / 100;
        if (v[10 + p] != final[p]) {
            out[0] = length;
            out[1] = 26 + p;
        }
    }
}

inline void replay_match(MahjaxLane &l, const signed char *walls, int capacity,
                         const int *actions, int width) {
    while (!l.error && !l.match.finished() && l.decisions < width)
        l.choose(l.index(actions[l.decisions]), false, walls, capacity);
}

inline void timed_match(MahjaxLane &l, const signed char *walls, int capacity) {
    while (!l.error && !l.match.finished() && l.decisions < 4096)
        l.choose(pick(l, l.seed, l.job), false, walls, capacity);
}
} // namespace riichi
