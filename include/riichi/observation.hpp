#pragma once

#include <array>
#include <span>

#include "riichi/game.hpp"

namespace riichi {

inline constexpr std::size_t kObservationChannels = 64;
inline constexpr std::size_t kObservationSize = kTileTypeCount * kObservationChannels;
inline constexpr int kObservationVersion = 1;

// Deliberately has no opponent concealed tiles, ura indicators or wall contents.
struct PublicPlayer {
    MeldList melds{};
    DiscardList river{};
    std::int32_t points = 0;
    std::uint8_t kita_count = 0;
    bool riichi = false;
    bool double_riichi = false;
    bool ippatsu_active = false;
};

struct SeatObservation {
    RuleProfile profile{};
    // Player slots are relative: self, next, opposite, previous (mod player count).
    std::array<PublicPlayer, 4> players{};
    FixedVector<Tile, 18> concealed{};
    FixedVector<Tile, 5> dora_indicators{};
    std::uint8_t seat = 0;
    std::uint8_t dealer_relative = 0;
    std::uint8_t current_relative = 0;
    TileType round_wind = kEast;
    TileType seat_wind = kEast;
    std::uint8_t honba = 0;
    std::uint8_t riichi_sticks = 0;
    std::uint8_t live_remaining = 0;
    Phase phase = Phase::Finished;
    std::optional<Tile> pending_tile{};
    PendingKind pending_kind = PendingKind::None;
    bool temporary_furiten = false;
    bool riichi_furiten = false;
};

// Throws on an invalid seat/profile. Copies fixed-size public state only.
[[nodiscard]] SeatObservation observe_seat(const Game& game, std::uint8_t seat);

// Row-major [34,64]. No allocation or hidden-state access in the encoder.
// Lookahead is optional and only defined at a 14-logical-tile discard decision.
void encode_observation(const SeatObservation& view,
                        std::span<float, kObservationSize> out,
                        bool lookahead = true) noexcept;

// Counts physical tiles known to this seat, including called tiles exactly once.
[[nodiscard]] TileCounts visible_tile_counts(const SeatObservation& view) noexcept;

} // namespace riichi
