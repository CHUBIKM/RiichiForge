#pragma once
// Common workload for CUDA, OpenMP and MahJax. The same table ID and
// discard ordinal produce the same draw from sorted physical tile kinds.
namespace riichi {
inline int tile_code(Tile t) { return t.red ? 34 + t.type / 9 : t.type; }
inline unsigned random_ordinal(unsigned seed, unsigned i, unsigned k) {
    unsigned x = i * 0x9e3779b9u + k * 0x85ebca6bu + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
inline void paired(Lane &l, int i, int count, unsigned seed, unsigned *output, signed char *trace) {
    unsigned hash = 0;
    int draws = 0;
    while (draws < count && !l.error && !l.match.finished() && l.decisions < count * 6) {
        auto &g = l.match.game();
        if (g.phase() == Phase::Reaction) {
            if (l.reactions[0].kind != ReactionKind::Pass) {
                l.error = 10;
                break;
            }
            l.choose(0, false);
            continue;
        }
        int freq[37] = {};
        int unique = 0;
        for (auto tile : g.player(l.seat).concealed)
            unique += !freq[tile_code(tile)]++;
        int rank = random_ordinal(seed, i, draws) % unsigned(unique);
        int tile = 0;
        for (; tile < 37; ++tile)
            if (freq[tile] && rank-- == 0)
                break;
        int chosen = -1;
        for (int j = 0; j < l.count(); ++j)
            if (l.turns[j].kind == TurnActionKind::Discard && tile_code(l.turns[j].tile) == tile) {
                chosen = j;
                break;
            }
        int drawn = tile_code(WallReplay::drawn(g));
        hash = hash * 16777619u + l.seat * 4096 + drawn * 64 + tile;
        if (trace) {
            auto row = trace + (i * count + draws) * 40;
            row[0] = l.seat;
            row[1] = drawn;
            row[2] = tile;
            for (int j = 0; j < 37; ++j)
                row[3 + j] = freq[j];
        }
        l.choose(chosen, false);
        ++draws;
    }
    output[4 * i] = hash;
    output[4 * i + 1] = l.decisions;
    output[4 * i + 2] = draws;
    output[4 * i + 3] = l.error;
}
} // namespace riichi
