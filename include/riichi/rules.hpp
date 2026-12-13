#pragma once

#include <array>
#include <cstdint>

#include "riichi/tile.hpp"

namespace riichi {

enum class Variant : std::uint8_t {
  FourPlayer,
  ThreePlayer,
};

enum class TsumoPayment : std::uint8_t {
  FourPlayerSplit,
  TsumoLoss,
  NorthBisection,
};

enum class MatchLength : std::uint8_t {
  EastOnly,
  EastSouth,
  SingleHand,
};

struct MatchRules {
  MatchLength length = MatchLength::EastSouth;
  bool allow_extra_round = true;
  bool automatic_agariyame = true;
  bool automatic_tenpaiyame = true;
  bool dealer_renchan_priority_on_double_ron = true;
  std::array<std::int8_t, 4> uma{15, 5, -5, -15};

  [[nodiscard]] constexpr std::uint8_t scheduled_rounds() const noexcept {
    return length == MatchLength::EastOnly ? 1 : 2;
  }
};

struct RuleProfile {
  Variant variant = Variant::FourPlayer;
  std::uint8_t player_count = 4;
  std::uint8_t dead_wall_tiles = 14;
  std::uint8_t rinshan_limit = 4;
  std::uint8_t max_dora_indicators = 5;
  std::uint8_t min_live_tiles_for_riichi = 4;
  std::int32_t starting_points = 25000;
  std::int32_t return_points = 30000;
  std::array<std::uint8_t, kTileTypeCount> copies{};
  std::array<std::uint8_t, kTileTypeCount> red_copies{};

  bool mahjax = false;  // red_4p, half, automatic round transitions
  bool allow_chi = true;
  bool allow_open_tanyao = true;
  bool allow_kita = false;
  bool kita_can_be_ron = false;
  bool kita_breaks_ippatsu = true;
  bool kita_keeps_menzen = true;
  bool allow_double_ron = true;
  bool allow_triple_ron = true;
  bool allow_kokushi_ankan_chankan = true;
  bool prohibit_kuikae = true;
  bool enable_local_yaku = false;
  bool abortive_nine_terminals = true;
  bool abortive_four_winds = true;
  bool abortive_four_riichi = true;
  bool abortive_four_kans = true;
  bool nagashi_mangan = true;
  bool immediate_tobi = true;
  TsumoPayment tsumo_payment = TsumoPayment::FourPlayerSplit;
  MatchRules match{};

  [[nodiscard]] static RuleProfile mahjong_soul_four_player() noexcept;
  [[nodiscard]] static RuleProfile mahjax_red_4p() noexcept;
  [[nodiscard]] static RuleProfile mahjong_soul_three_player() noexcept;

  [[nodiscard]] constexpr bool tile_enabled(TileType type) const noexcept {
    return type < kTileTypeCount && copies[type] != 0;
  }

  [[nodiscard]] constexpr std::uint16_t total_tiles() const noexcept {
    std::uint16_t total = 0;
    for (const auto copies_for_type : copies) {
      total = static_cast<std::uint16_t>(total + copies_for_type);
    }
    return total;
  }

  // Validate the fixed storage and wall layout supported by this engine.
  [[nodiscard]] bool is_valid() const noexcept;

  [[nodiscard]] bool sequence_allowed(TileType start) const noexcept;
  [[nodiscard]] TileType dora_successor(TileType indicator) const noexcept;
};

} // namespace riichi
