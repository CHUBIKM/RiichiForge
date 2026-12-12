#pragma once
#include "riichi/match.hpp"
#include "riichi/observation.hpp"
#include <bit>

namespace riichi {
inline unsigned float_bits(float x) {
#ifdef __CUDACC_RTC__
    return __float_as_uint(x);
#else
    return std::bit_cast<unsigned>(x);
#endif
}
inline std::uint64_t hand_seed(std::uint64_t root, std::size_t index) {
    auto x = root + 0x9e3779b97f4a7c15ULL * index;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::array<float, 16> frame_context(const Match &match, const SeatObservation &v, unsigned dealer,
                                           unsigned seat) {
    const bool turn = v.phase == Phase::Discard;
    const auto &self = v.players[0];
    return {match.round_index() / 3.f,
            match.hand_index() / 3.f,
            v.dealer_relative / 3.f,
            v.current_relative / 3.f,
            float(v.temporary_furiten),
            float(v.riichi_furiten),
            ((dealer + 4 - seat) % 4) / 3.f,
            0.f,
            v.honba / 10.f,
            v.riichi_sticks / 10.f,
            v.live_remaining / 70.f,
            float(!turn),
            float(match.round_index() >= 2),
            float(self.riichi),
            float(self.double_riichi),
            float(self.ippatsu_active)};
}

// 96 words of public state. See discard.cu for the reverse mapping.
inline void pack_frame(std::uint32_t *f, std::uint64_t seed, std::int64_t first_job, const Match &match,
                       unsigned dealer, unsigned seat, const TurnActionList &turns, const ReactionList &legal,
                       std::int64_t job, unsigned decisions, unsigned hand) {
    for (int i = 0; i < 96; ++i)
        f[i] = 0;
    const auto v = observe_seat(match.game(), seat);
    const bool turn = v.phase == Phase::Discard;
    const auto visible = visible_tile_counts(v);
    const auto count = tile_counts(v.concealed.span());
    for (TileType t = 0; t < 34; ++t)
        f[t] = count[t] + (visible[t] << 3);
    for (const auto tile : v.concealed)
        if (tile.red)
            f[tile.type] += 1u << 24;
    for (const auto tile : v.dora_indicators) {
        f[tile.type] += 1u << 18;
        f[v.profile.dora_successor(tile.type)] += 1u << 21;
        if (tile.red)
            f[tile.type] += 1u << 27;
    }
    if (v.pending_tile && v.pending_tile->red &&
        (v.pending_kind == PendingKind::ClosedKan || v.pending_kind == PendingKind::AddedKan))
        f[v.pending_tile->type] += 1u << 27;
    const auto set_tile = [&](unsigned pos, unsigned code) { f[34 + pos / 4] |= code << (8 * (pos % 4)); };
    for (unsigned p = 0; p < 4; ++p) {
        const auto &player = v.players[p];
        const auto unit = 1u << (6 + p * 3);
        for (const auto &meld : player.melds) {
            if (meld.kind == MeldKind::Sequence) {
                for (int j = 0; j < 3; ++j)
                    f[meld.tile + j] += unit;
                f[(meld.tile / 9) * 9 + 4] += unsigned(meld.red_count) << 27;
            } else {
                f[meld.tile] += (meld.kind == MeldKind::Quad ? 4 : 3) * unit;
                f[meld.tile] += unsigned(meld.red_count) << 27;
            }
        }
        for (const auto &d : player.river)
            if (d.tile.red && !d.called)
                f[d.tile.type] += 1u << 27;
        for (unsigned j = 0; j < 6; ++j) {
            auto n = player.river.size();
            set_tile(p * 6 + j, j < n ? player.river[n - 1 - j].tile.type : 255u);
        }
        f[41 + p] = float_bits(player.points / 50000.f);
        f[87] |= unsigned(player.riichi) << p;
    }
    set_tile(24, v.round_wind);
    set_tile(25, v.seat_wind);
    f[87] |= (unsigned(v.dealer_relative == 0) << 4) | (unsigned(!turn) << 5);
    const auto ctx = frame_context(match, v, dealer, seat);
    for (int i = 0; i < 16; ++i)
        f[45 + i] = float_bits(ctx[i]);
    const auto n = turn ? turns.size() : legal.size();
    f[61] = static_cast<unsigned>(n);
    for (std::size_t i = 0; i < n; ++i) {
        unsigned kind = turn ? unsigned(turns[i].kind) : 7 + unsigned(legal[i].kind);
        auto tile = turn ? turns[i].tile : v.pending_tile.value();
        if (!turn && legal[i].kind == ReactionKind::Chi)
            tile.type = legal[i].chi_start;
        unsigned code = kind | (unsigned(tile.type) << 4) | (unsigned(tile.red) << 12);
        f[62 + i / 2] |= code << (16 * (i % 2));
    }
    // Same SplitMix64 stream as ppo._deterministic_uniform.
    auto x = (seed ^ 0xA0761D6478BD642FULL) + std::uint64_t(job) * 0x9e3779b97f4a7c15ULL +
             std::uint64_t(decisions) * 0xbf58476d1ce4e5b9ULL;
    x = hand_seed(x, 0);
    f[86] = float_bits((float(x >> 40) + .5f) * 0x1p-24f);
    f[88] = static_cast<unsigned>(job - first_job);
    f[89] = seat;
    f[90] = hand;
}
} // namespace riichi
