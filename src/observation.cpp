#include "riichi/observation.hpp"

#include <algorithm>
#include <stdexcept>

namespace riichi {
namespace {

void add_meld(TileCounts& counts, const Meld& meld) noexcept {
    if (meld.kind == MeldKind::Sequence) {
        for (TileType offset = 0; offset < 3; ++offset) {
            ++counts[meld.tile + offset];
        }
    } else {
        counts[meld.tile] += meld.kind == MeldKind::Quad ? 4 : 3;
    }
}

} // namespace

SeatObservation observe_seat(const Game& game, std::uint8_t seat) {
    const auto& profile = game.profile();
    if (!profile.is_valid() || seat >= profile.player_count) {
#ifdef __CUDACC_RTC__
        __trap();
#else
        throw std::invalid_argument("observation seat/profile is invalid");
#endif
    }
    SeatObservation view{};
    view.profile = profile;
    view.seat = seat;
    const auto relative = [seat, &profile](std::uint8_t player) {
        return static_cast<std::uint8_t>((player + profile.player_count - seat) % profile.player_count);
    };
    view.dealer_relative = relative(game.dealer());
    view.current_relative = relative(game.current_player());
    view.round_wind = game.round_wind();
    view.seat_wind = static_cast<TileType>(kEast +
        (seat + profile.player_count - game.dealer()) % profile.player_count);
    view.honba = game.honba();
    view.riichi_sticks = game.riichi_sticks();
    view.phase = game.phase();
    view.pending_tile = game.pending_tile();
    view.pending_kind = game.pending_kind();
    view.live_remaining = game.wall().live_tiles_remaining();
    for (std::uint8_t i = 0; i < game.wall().visible_dora_count(); ++i) {
        static_cast<void>(view.dora_indicators.push_back(game.wall().dora_indicator(i)));
    }
    const auto& self = game.player(seat);
    view.concealed = self.concealed;
    view.temporary_furiten = self.temporary_furiten;
    view.riichi_furiten = self.riichi_furiten;
    for (std::uint8_t i = 0; i < profile.player_count; ++i) {
        const auto& source = game.player(i);
        view.players[relative(i)] = PublicPlayer{
            .melds = source.melds, .river = source.river, .points = source.points,
            .kita_count = source.kita_count, .riichi = source.riichi,
            .double_riichi = source.double_riichi, .ippatsu_active = source.ippatsu_active};
    }
    return view;
}

TileCounts visible_tile_counts(const SeatObservation& view) noexcept {
    auto counts = tile_counts(view.concealed.span());
    for (const auto& tile : view.dora_indicators) {
        ++counts[tile.type];
    }
    for (std::uint8_t i = 0; i < view.profile.player_count; ++i) {
        const auto& player = view.players[i];
        for (const auto& meld : player.melds) {
            add_meld(counts, meld);
        }
        for (const auto& discard : player.river) {
            if (!discard.called) {
                ++counts[discard.tile.type];
            }
        }
        counts[kNorth] += player.kita_count;
    }
    // Declaration tiles have already left concealed storage but are not yet
    // in a meld. Discards and kita are already counted by river/kita_count.
    if (view.pending_tile && view.pending_kind == PendingKind::ClosedKan) {
        counts[view.pending_tile->type] += 4;
    } else if (view.pending_tile && view.pending_kind == PendingKind::AddedKan) {
        ++counts[view.pending_tile->type];
    }
    return counts;
}

#ifndef __CUDACC_RTC__
void encode_observation(const SeatObservation& view,
                        std::span<float, kObservationSize> out, bool lookahead) noexcept {
    std::fill(out.begin(), out.end(), 0.0F);
    const auto set = [&out](TileType tile, std::size_t channel, float value) {
        out[static_cast<std::size_t>(tile) * kObservationChannels + channel] = value;
    };
    const auto broadcast = [&set](std::size_t channel, float value) {
        for (TileType tile = 0; tile < kTileTypeCount; ++tile) {
            set(tile, channel, value);
        }
    };
    const auto counts = tile_counts(view.concealed.span());
    for (TileType tile = 0; tile < kTileTypeCount; ++tile) {
        for (std::uint8_t k = 0; k < 4; ++k) {
            set(tile, k, counts[tile] > k ? 1.0F : 0.0F);
        }
    }
    for (const auto& tile : view.concealed) {
        if (tile.red) {
            out[static_cast<std::size_t>(tile.type) * kObservationChannels + 10] += 0.25F;
        }
    }
    for (const auto& indicator : view.dora_indicators) {
        out[static_cast<std::size_t>(indicator.type) * kObservationChannels + 8] += 0.2F;
        const auto dora = view.profile.dora_successor(indicator.type);
        out[static_cast<std::size_t>(dora) * kObservationChannels + 9] += 0.2F;
        if (indicator.red) {
            out[static_cast<std::size_t>(indicator.type) * kObservationChannels + 11] += 0.25F;
        }
    }
    if (view.pending_tile && view.pending_tile->red &&
        (view.pending_kind == PendingKind::ClosedKan || view.pending_kind == PendingKind::AddedKan)) {
        out[static_cast<std::size_t>(view.pending_tile->type) * kObservationChannels + 11] += 0.25F;
    }
    for (std::uint8_t i = 0; i < view.profile.player_count; ++i) {
        const auto& player = view.players[i];
        TileCounts meld_counts{};
        for (const auto& meld : player.melds) {
            add_meld(meld_counts, meld);
            const auto red_tile = meld.kind == MeldKind::Sequence
                ? static_cast<TileType>((meld.tile / 9) * 9 + 4) : meld.tile;
            out[static_cast<std::size_t>(red_tile) * kObservationChannels + 11] +=
                static_cast<float>(meld.red_count) / 4.0F;
        }
        for (TileType tile = 0; tile < kTileTypeCount; ++tile) {
            set(tile, 4 + i, static_cast<float>(meld_counts[tile]) / 4.0F);
        }
        for (const auto& discard : player.river) {
            if (discard.tile.red && !discard.called) {
                out[static_cast<std::size_t>(discard.tile.type) * kObservationChannels + 11] += 0.25F;
            }
        }
        const auto recent = std::min<std::size_t>(6, player.river.size());
        for (std::size_t j = 0; j < recent; ++j) {
            set(player.river[player.river.size() - 1 - j].tile.type, 12 + i * 6 + j, 1.0F);
        }
        broadcast(40 + i, static_cast<float>(player.points) / 50000.0F);
        broadcast(52 + i, player.riichi ? 1.0F : 0.0F);
    }
    set(view.round_wind, 36, 1.0F);
    set(view.seat_wind, 37, 1.0F);
    broadcast(38, view.dealer_relative == 0 ? 1.0F : 0.0F);
    broadcast(39, view.phase == Phase::Reaction ? 1.0F : 0.0F);
    broadcast(44, static_cast<float>(view.honba) / 10.0F);
    broadcast(45, static_cast<float>(view.riichi_sticks) / 10.0F);
    broadcast(46, static_cast<float>(view.live_remaining) / 70.0F);
    broadcast(47, static_cast<float>(view.profile.player_count) / 4.0F);

    const auto& melds = view.players[0].melds;
    if (!lookahead || view.phase != Phase::Discard || view.current_relative != 0 ||
        view.concealed.size() + 3 * melds.size() != 14) {
        return;
    }
    const auto visible = visible_tile_counts(view);
    const auto analysis = HandAnalyzer::analyze_discards(counts, melds.span(), visible, view.profile);
    for (TileType tile = 0; tile < kTileTypeCount; ++tile) {
        if (analysis.shanten[tile] == 99) { continue; }
        const auto shanten = analysis.shanten[tile];
        if (shanten >= 0 && shanten <= 3) {
            set(tile, 48 + static_cast<std::size_t>(shanten), 1.0F);
        }
        const auto ukeire = analysis.ukeire[tile];
        constexpr std::array<int, 7> upper_bounds{0, 4, 8, 16, 32, 64, 96};
        const auto bucket = static_cast<std::size_t>(std::lower_bound(
            upper_bounds.begin(), upper_bounds.end(), ukeire) - upper_bounds.begin());
        set(tile, 56 + bucket, 1.0F);
    }
}

#endif
} // namespace riichi
