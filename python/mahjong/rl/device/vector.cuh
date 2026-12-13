#pragma once
#include "device/mahjax.cuh"

namespace riichi {
// Both backends expose the staged 87-ID protocol. A lane's job number is
// lane_index + episode_index * batch_size. Other lanes never affect its RNG.
inline RuleProfile batch_rules(int soul, int length) {
    auto p = soul ? RuleProfile::mahjong_soul_four_player() : RuleProfile::mahjax_red_4p();
    if (length == 1)
        p.match.length = MatchLength::SingleHand;
    if (length == 4)
        p.match.length = MatchLength::EastOnly;
    return p;
}

RIICHI_DEVICE_CALL inline void start_lane(MahjaxLane &l, int i, int n, U64 seed, bool advance, int soul,
                                          int length, const signed char *deck, const int *dealer) {
    const long long id = advance ? l.job + n : i;
    const int first = dealer ? dealer[i] : (i + id / n) % 4;
    if (advance)
        seed = l.seed;
    l = MahjaxLane(batch_rules(soul, length));
    l.start(seed, id, deck ? deck + 136 * i : nullptr, first);
    l.seek(false);
}

// No sampling uniforms or stream identifiers in the policy observation.
// The last word is the actual last draw (own turn only), or -1.
inline void public_row(const MahjaxLane &l, unsigned *frame, int *stats) {
    l.emit(frame);
    frame[86] = frame[88] = 0;
    const auto &g = l.match.game();
    frame[95] = (!l.error && !l.match.finished() && g.phase() == Phase::Discard &&
                 g.draw_source() != DrawSource::None)
                    ? tile_code(WallReplay::drawn(g))
                    : unsigned(-1);
    l.stats(stats);
    stats[30] = (!l.error && !l.match.finished()) ? int(l.seat) : -1;
}

inline void step_lane(MahjaxLane &l, long long action, int limit) {
    if (l.error || l.match.finished())
        return;
    l.choose(action >= 0 && action < 87 ? l.index(int(action)) : -1, false);
    if (limit && !l.error && !l.match.finished() && l.decisions >= limit)
        l.error = 13;
}

inline void privileged_row(const MahjaxLane &l, int *out) {
    for (int j = 0; j < 182; ++j)
        out[j] = 0;
    const auto &g = l.match.game();
    for (int p = 0; p < 4; ++p)
        for (auto t : g.player(p).concealed)
            ++out[37 * p + tile_code(t)];
    auto live = g.wall().training_live_counts();
    for (int j = 0; j < 34; ++j)
        out[148 + j] = live[j];
}
} // namespace riichi
