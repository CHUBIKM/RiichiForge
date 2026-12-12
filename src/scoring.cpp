#include "riichi/scoring.hpp"

#include <algorithm>
#include <array>

namespace riichi {

namespace {

struct ShapeStats {
  TileCounts all_tiles{};
  std::array<std::uint8_t, kTileTypeCount> sequence_starts{};
  std::array<std::uint8_t, kTileTypeCount> triplet_types{};
  std::uint8_t sequence_count = 0;
  std::uint8_t triplet_count = 0;
  std::uint8_t quad_count = 0;
  std::uint8_t closed_triplet_count = 0;
  bool closed = true;
};

[[nodiscard]] bool is_value_tile(TileType tile,
                                 const ScoreContext &context) noexcept {
  return tile == kWhite || tile == kGreen || tile == kRed ||
         tile == context.seat_wind || tile == context.round_wind;
}

[[nodiscard]] std::uint8_t pair_fu(TileType tile,
                                   const ScoreContext &context) noexcept {
  std::uint8_t result = 0;
  if (tile == kWhite || tile == kGreen || tile == kRed) {
    result = static_cast<std::uint8_t>(result + 2);
  }
  if (tile == context.seat_wind) {
    result = static_cast<std::uint8_t>(result + 2);
  }
  if (tile == context.round_wind) {
    result = static_cast<std::uint8_t>(result + 2);
  }
  return result;
}

void add_meld_tiles(TileCounts &counts, const Meld &meld) noexcept {
  if (meld.kind == MeldKind::Sequence) {
    ++counts[meld.tile];
    ++counts[static_cast<TileType>(meld.tile + 1)];
    ++counts[static_cast<TileType>(meld.tile + 2)];
    return;
  }
  const auto amount = meld.kind == MeldKind::Quad ? 4U : 3U;
  counts[meld.tile] = static_cast<std::uint8_t>(counts[meld.tile] + amount);
}

[[nodiscard]] ShapeStats make_stats(const TileCounts &concealed,
                                    std::span<const Meld> melds,
                                    const Decomposition &decomposition,
                                    const WinPlacement &placement,
                                    const ScoreContext &context) noexcept {
  ShapeStats stats{};
  stats.all_tiles = concealed;
  for (const auto &meld : melds) {
    add_meld_tiles(stats.all_tiles, meld);
  }
  stats.closed = hand_is_closed(melds);

  for (std::uint8_t index = 0; index < decomposition.group_count; ++index) {
    const auto &group = decomposition.groups[index];
    if (group.kind == MeldKind::Sequence) {
      ++stats.sequence_count;
      ++stats.sequence_starts[group.tile];
      continue;
    }
    ++stats.triplet_count;
    ++stats.triplet_types[group.tile];
    if (group.kind == MeldKind::Quad) {
      ++stats.quad_count;
    }
    const bool completed_by_ron =
        context.method == WinMethod::Ron && placement.group_index == index;
    if (!group.open && !completed_by_ron) {
      ++stats.closed_triplet_count;
    }
  }
  return stats;
}

[[nodiscard]] bool all_tiles_match(const TileCounts &counts,
                                   bool (*predicate)(TileType)) noexcept {
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (counts[type] != 0 && !predicate(type)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool all_simples(const TileCounts &counts) noexcept {
  return all_tiles_match(counts, is_simple);
}

[[nodiscard]] bool all_terminals_or_honors(const TileCounts &counts) noexcept {
  return all_tiles_match(counts, is_terminal_or_honor);
}

[[nodiscard]] bool all_terminals(const TileCounts &counts) noexcept {
  return all_tiles_match(counts, is_terminal);
}

[[nodiscard]] bool all_honors(const TileCounts &counts) noexcept {
  return all_tiles_match(counts, is_honor);
}

[[nodiscard]] bool all_green(const TileCounts &counts) noexcept {
  static constexpr std::array<TileType, 6> kGreenTiles = {
      make_tile(Suit::Sou, 2), make_tile(Suit::Sou, 3), make_tile(Suit::Sou, 4),
      make_tile(Suit::Sou, 6), make_tile(Suit::Sou, 8), kGreen,
  };
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (counts[type] != 0 && std::find(kGreenTiles.begin(), kGreenTiles.end(),
                                       type) == kGreenTiles.end()) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::uint8_t suited_mask(const TileCounts &counts) noexcept {
  std::uint8_t mask = 0;
  for (TileType type = 0; type < 27; ++type) {
    if (counts[type] != 0) {
      mask = static_cast<std::uint8_t>(
          mask | (1U << static_cast<unsigned>(suit_of(type))));
    }
  }
  return mask;
}

[[nodiscard]] bool has_honor(const TileCounts &counts) noexcept {
  for (TileType type = kEast; type < kTileTypeCount; ++type) {
    if (counts[type] != 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool group_has_terminal_or_honor(const Group &group) noexcept {
  if (group.kind == MeldKind::Sequence) {
    const auto rank = rank_of(group.tile);
    return rank == 1 || rank == 7;
  }
  return is_terminal_or_honor(group.tile);
}

[[nodiscard]] bool group_has_terminal_no_honor(const Group &group) noexcept {
  if (group.kind == MeldKind::Sequence) {
    const auto rank = rank_of(group.tile);
    return rank == 1 || rank == 7;
  }
  return is_terminal(group.tile);
}

[[nodiscard]] bool has_chanta(const Decomposition &decomposition) noexcept {
  if (decomposition.shape != HandShape::Standard ||
      !is_terminal_or_honor(decomposition.pair)) {
    return false;
  }
  bool has_sequence = false;
  for (std::uint8_t index = 0; index < decomposition.group_count; ++index) {
    const auto &group = decomposition.groups[index];
    if (!group_has_terminal_or_honor(group)) {
      return false;
    }
    has_sequence = has_sequence || group.kind == MeldKind::Sequence;
  }
  return has_sequence;
}

[[nodiscard]] bool has_junchan(const Decomposition &decomposition) noexcept {
  if (decomposition.shape != HandShape::Standard ||
      !is_terminal(decomposition.pair)) {
    return false;
  }
  bool has_sequence = false;
  for (std::uint8_t index = 0; index < decomposition.group_count; ++index) {
    const auto &group = decomposition.groups[index];
    if (!group_has_terminal_no_honor(group)) {
      return false;
    }
    has_sequence = has_sequence || group.kind == MeldKind::Sequence;
  }
  return has_sequence;
}

[[nodiscard]] bool has_sanshoku_doujun(const ShapeStats &stats) noexcept {
  for (std::uint8_t rank = 1; rank <= 7; ++rank) {
    const auto man = make_tile(Suit::Man, rank);
    const auto pin = make_tile(Suit::Pin, rank);
    const auto sou = make_tile(Suit::Sou, rank);
    if (stats.sequence_starts[man] != 0 && stats.sequence_starts[pin] != 0 &&
        stats.sequence_starts[sou] != 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool has_ittsu(const ShapeStats &stats) noexcept {
  for (const auto suit : {Suit::Man, Suit::Pin, Suit::Sou}) {
    if (stats.sequence_starts[make_tile(suit, 1)] != 0 &&
        stats.sequence_starts[make_tile(suit, 4)] != 0 &&
        stats.sequence_starts[make_tile(suit, 7)] != 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool has_sanshoku_doukou(const ShapeStats &stats) noexcept {
  for (std::uint8_t rank = 1; rank <= 9; ++rank) {
    const auto man = make_tile(Suit::Man, rank);
    const auto pin = make_tile(Suit::Pin, rank);
    const auto sou = make_tile(Suit::Sou, rank);
    if (stats.triplet_types[man] != 0 && stats.triplet_types[pin] != 0 &&
        stats.triplet_types[sou] != 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool has_shousangen(const ShapeStats &stats,
                                  TileType pair) noexcept {
  const auto dragon_triplets =
      static_cast<std::uint8_t>(stats.triplet_types[kWhite] != 0) +
      static_cast<std::uint8_t>(stats.triplet_types[kGreen] != 0) +
      static_cast<std::uint8_t>(stats.triplet_types[kRed] != 0);
  return dragon_triplets == 2 && is_dragon(pair);
}

[[nodiscard]] bool has_daisangen(const ShapeStats &stats) noexcept {
  return stats.triplet_types[kWhite] != 0 && stats.triplet_types[kGreen] != 0 &&
         stats.triplet_types[kRed] != 0;
}

[[nodiscard]] bool has_shousuushi(const ShapeStats &stats,
                                  TileType pair) noexcept {
  std::uint8_t wind_triplets = 0;
  for (TileType wind = kEast; wind <= kNorth; ++wind) {
    wind_triplets = static_cast<std::uint8_t>(wind_triplets +
                                              (stats.triplet_types[wind] != 0));
  }
  return wind_triplets == 3 && is_wind(pair);
}

[[nodiscard]] bool has_daisuushi(const ShapeStats &stats) noexcept {
  for (TileType wind = kEast; wind <= kNorth; ++wind) {
    if (stats.triplet_types[wind] == 0) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool has_ryanpeikou(const ShapeStats &stats) noexcept {
  if (stats.sequence_count != 4) {
    return false;
  }
  std::uint8_t pairs = 0;
  for (const auto count : stats.sequence_starts) {
    if (count == 2) {
      ++pairs;
    } else if (count > 2) {
      return false;
    }
  }
  return pairs == 2;
}

[[nodiscard]] bool has_iipeikou(const ShapeStats &stats) noexcept {
  return std::any_of(stats.sequence_starts.begin(), stats.sequence_starts.end(),
                     [](std::uint8_t count) { return count >= 2; });
}

[[nodiscard]] bool local_yaku_enabled(const RuleProfile &profile) noexcept {
  return profile.enable_local_yaku && profile.variant == Variant::FourPlayer;
}

[[nodiscard]] bool has_uumensai(const TileCounts &counts) noexcept {
  bool man = false;
  bool pin = false;
  bool sou = false;
  bool wind = false;
  bool dragon = false;
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (counts[type] == 0) {
      continue;
    }
    switch (suit_of(type)) {
    case Suit::Man:
      man = true;
      break;
    case Suit::Pin:
      pin = true;
      break;
    case Suit::Sou:
      sou = true;
      break;
    case Suit::Honor:
    case Suit::Invalid:
      wind = wind || is_wind(type);
      dragon = dragon || is_dragon(type);
      break;
    }
  }
  return man && pin && sou && wind && dragon;
}

[[nodiscard]] bool has_sanrenkou(const ShapeStats &stats) noexcept {
  for (const auto suit : {Suit::Man, Suit::Pin, Suit::Sou}) {
    for (std::uint8_t rank = 1; rank <= 7; ++rank) {
      const auto first = make_tile(suit, rank);
      if (stats.triplet_types[first] != 0 &&
          stats.triplet_types[static_cast<TileType>(first + 1)] != 0 &&
          stats.triplet_types[static_cast<TileType>(first + 2)] != 0) {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] bool has_isshoku_sanjun(const ShapeStats &stats) noexcept {
  return std::any_of(stats.sequence_starts.begin(), stats.sequence_starts.end(),
                     [](std::uint8_t count) { return count >= 3; });
}

[[nodiscard]] bool has_shiiaruraotai(const Decomposition &decomposition,
                                     const WinPlacement &placement) noexcept {
  return decomposition.shape == HandShape::Standard &&
         decomposition.group_count == 4 && placement.wait == WaitShape::Tanki &&
         std::all_of(decomposition.groups.begin(),
                     decomposition.groups.begin() + decomposition.group_count,
                     [](const Group &group) { return group.open; });
}

[[nodiscard]] bool has_wheel(const TileCounts &counts, Suit suit) noexcept {
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    const auto expected =
        suit_of(type) == suit && rank_of(type) >= 2 && rank_of(type) <= 8 ? 2
                                                                          : 0;
    if (counts[type] != expected) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool has_daichisei(const TileCounts &counts) noexcept {
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    const auto expected = is_honor(type) ? 2 : 0;
    if (counts[type] != expected) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool is_chuuren(const TileCounts &concealed,
                              std::span<const Meld> melds,
                              const RuleProfile &profile,
                              TileType winning_tile) noexcept {
  if (!melds.empty() || count_tiles(concealed) != 14 ||
      winning_tile >= kTileTypeCount) {
    return false;
  }
  const auto mask = suited_mask(concealed);
  if (mask == 0 || (mask & static_cast<std::uint8_t>(mask - 1U)) != 0 ||
      has_honor(concealed)) {
    return false;
  }
  Suit target_suit = Suit::Invalid;
  for (const auto suit : {Suit::Man, Suit::Pin, Suit::Sou}) {
    const auto first = make_tile(suit, 1);
    if ((mask & (1U << static_cast<unsigned>(suit))) != 0) {
      target_suit = suit;
      if (!profile.tile_enabled(first) ||
          !profile.tile_enabled(make_tile(suit, 9))) {
        return false;
      }
    }
  }
  if (target_suit == Suit::Invalid || suit_of(winning_tile) != target_suit) {
    return false;
  }

  for (std::uint8_t rank = 1; rank <= 9; ++rank) {
    const auto type = make_tile(target_suit, rank);
    const auto minimum = rank == 1 || rank == 9 ? 3 : 1;
    if (concealed[type] < minimum) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool is_junsei_chuuren(const TileCounts &concealed,
                                     TileType winning_tile) noexcept {
  if (!is_suited(winning_tile) || concealed[winning_tile] == 0) {
    return false;
  }
  const auto suit = suit_of(winning_tile);
  auto prior = concealed;
  --prior[winning_tile];
  for (std::uint8_t rank = 1; rank <= 9; ++rank) {
    const auto type = make_tile(suit, rank);
    const auto expected = rank == 1 || rank == 9 ? 3 : 1;
    if (prior[type] != expected) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool is_kokushi_13_wait(const TileCounts &concealed,
                                      TileType winning_tile) noexcept {
  if (winning_tile >= kTileTypeCount || concealed[winning_tile] != 2) {
    return false;
  }
  static constexpr std::array<TileType, 13> kKokushiTiles = {
      make_tile(Suit::Man, 1),
      make_tile(Suit::Man, 9),
      make_tile(Suit::Pin, 1),
      make_tile(Suit::Pin, 9),
      make_tile(Suit::Sou, 1),
      make_tile(Suit::Sou, 9),
      kEast,
      kSouth,
      kWest,
      kNorth,
      kWhite,
      kGreen,
      kRed,
  };
  for (const auto type : kKokushiTiles) {
    const auto expected = type == winning_tile ? 2 : 1;
    if (concealed[type] != expected) {
      return false;
    }
  }
  return true;
}

void add_normal(ScoreResult &result, Yaku yaku, std::uint8_t han,
                bool counts_as_yaku = true) noexcept {
  static_cast<void>(result.yaku.push_back(YakuValue{.yaku = yaku, .han = han}));
  result.han = static_cast<std::uint8_t>(result.han + han);
  if (counts_as_yaku) {
    result.yaku_han = static_cast<std::uint8_t>(result.yaku_han + han);
  }
}

void add_yakuman(ScoreResult &result, Yaku yaku,
                 std::uint8_t multiplier = 1) noexcept {
  static_cast<void>(result.yaku.push_back(
      YakuValue{.yaku = yaku, .yakuman_multiplier = multiplier}));
  result.yakuman_multiplier =
      static_cast<std::uint8_t>(result.yakuman_multiplier + multiplier);
}

[[nodiscard]] std::int32_t base_points_for(std::uint8_t han, std::uint16_t fu,
                                           std::uint8_t yakuman,
                                           Limit &limit) noexcept {
  if (yakuman != 0) {
    limit = Limit::Yakuman;
    return 8000 * yakuman;
  }
  if (han >= 13) {
    limit = Limit::Yakuman;
    return 8000;
  }
  if (han >= 11) {
    limit = Limit::Sanbaiman;
    return 6000;
  }
  if (han >= 8) {
    limit = Limit::Baiman;
    return 4000;
  }
  if (han >= 6) {
    limit = Limit::Haneman;
    return 3000;
  }
  const auto raw =
      static_cast<std::int32_t>(fu) * (1 << static_cast<int>(han + 2));
  if (han == 5 || raw >= 2000) {
    limit = Limit::Mangan;
    return 2000;
  }
  limit = Limit::None;
  return raw;
}

[[nodiscard]] std::uint16_t calculate_fu(const Decomposition &decomposition,
                                         const ShapeStats &stats,
                                         const WinPlacement &placement,
                                         const ScoreContext &context,
                                         bool pinfu) noexcept {
  if (decomposition.shape == HandShape::SevenPairs) {
    return 25;
  }
  if (decomposition.shape != HandShape::Standard) {
    return 0;
  }

  std::uint16_t fu = 20;
  if (context.method == WinMethod::Ron && stats.closed) {
    fu = static_cast<std::uint16_t>(fu + 10);
  }
  if (context.method == WinMethod::Tsumo && !pinfu) {
    fu = static_cast<std::uint16_t>(fu + 2);
  }
  fu = static_cast<std::uint16_t>(fu + pair_fu(decomposition.pair, context));

  for (std::uint8_t index = 0; index < decomposition.group_count; ++index) {
    const auto &group = decomposition.groups[index];
    if (group.kind == MeldKind::Sequence) {
      continue;
    }
    const bool terminal_or_honor = is_terminal_or_honor(group.tile);
    const bool treated_open = group.open || (context.method == WinMethod::Ron &&
                                             placement.group_index == index);
    if (group.kind == MeldKind::Quad) {
      const auto amount = terminal_or_honor ? (treated_open ? 16 : 32)
                                            : (treated_open ? 8 : 16);
      fu = static_cast<std::uint16_t>(fu + amount);
    } else {
      const auto amount =
          terminal_or_honor ? (treated_open ? 4 : 8) : (treated_open ? 2 : 4);
      fu = static_cast<std::uint16_t>(fu + amount);
    }
  }

  if (placement.wait == WaitShape::Kanchan ||
      placement.wait == WaitShape::Penchan ||
      placement.wait == WaitShape::Tanki) {
    fu = static_cast<std::uint16_t>(fu + 2);
  }
  if (fu == 20 && !(pinfu && context.method == WinMethod::Tsumo)) {
    fu = 30;
  }
  return static_cast<std::uint16_t>(((fu + 9) / 10) * 10);
}

[[nodiscard]] RIICHI_DEVICE_CALL ScoreResult
evaluate_decomposition(const TileCounts &concealed, std::span<const Meld> melds,
                       const RuleProfile &profile, const ScoreContext &context,
                       const Decomposition &decomposition,
                       const WinPlacement &placement) noexcept {
  ScoreResult result{};
  const auto stats =
      make_stats(concealed, melds, decomposition, placement, context);
  const bool one_suit =
      suited_mask(stats.all_tiles) != 0 &&
      (suited_mask(stats.all_tiles) &
       static_cast<std::uint8_t>(suited_mask(stats.all_tiles) - 1U)) == 0;
  const bool honors = has_honor(stats.all_tiles);
  const bool local = local_yaku_enabled(profile);
  const bool local_daichisei = local &&
                               decomposition.shape == HandShape::SevenPairs &&
                               has_daichisei(concealed);

  if (context.tenhou) {
    add_yakuman(result, Yaku::Tenhou);
  }
  if (context.chiihou) {
    add_yakuman(result, Yaku::Chiihou);
  }
  if (local && context.renhou) {
    add_yakuman(result, Yaku::Renhou);
  }
  if (local && decomposition.shape == HandShape::SevenPairs) {
    if (has_wheel(concealed, Suit::Pin)) {
      add_yakuman(result, Yaku::Daisharin);
    } else if (has_wheel(concealed, Suit::Sou)) {
      add_yakuman(result, Yaku::Daichikurin);
    } else if (has_wheel(concealed, Suit::Man)) {
      add_yakuman(result, Yaku::Daisuurin);
    }
  }
  if (local && context.double_riichi && (context.haitei || context.houtei)) {
    add_yakuman(result, Yaku::IshiNoUeNiMoSannen);
  }
  if (local_daichisei) {
    add_yakuman(result, Yaku::Daichisei, 2);
  }
  if (decomposition.shape == HandShape::ThirteenOrphans) {
    add_yakuman(result,
                is_kokushi_13_wait(concealed, context.winning_tile)
                    ? Yaku::Kokushi13Wait
                    : Yaku::KokushiMusou,
                !profile.mahjax && is_kokushi_13_wait(concealed, context.winning_tile) ? 2 : 1);
  }
  if (decomposition.shape == HandShape::Standard) {
    if (stats.closed_triplet_count == 4) {
      const bool tanki = placement.wait == WaitShape::Tanki;
      add_yakuman(result, tanki ? Yaku::SuuankouTanki : Yaku::Suuankou,
                  !profile.mahjax && tanki ? 2 : 1);
    }
    if (has_daisangen(stats)) {
      add_yakuman(result, Yaku::Daisangen);
    }
    if (has_daisuushi(stats)) {
      add_yakuman(result, Yaku::Daisuushi, profile.mahjax ? 1 : 2);
    } else if (has_shousuushi(stats, decomposition.pair)) {
      add_yakuman(result, Yaku::Shousuushi);
    }
    if (stats.quad_count == 4) {
      add_yakuman(result, Yaku::Suukantsu);
    }
  }
  if (!local_daichisei && all_honors(stats.all_tiles)) {
    add_yakuman(result, Yaku::Tsuuiisou);
  }
  if (all_terminals(stats.all_tiles)) {
    add_yakuman(result, Yaku::Chinroutou);
  }
  if (all_green(stats.all_tiles)) {
    add_yakuman(result, Yaku::Ryuuiisou);
  }
  if (is_chuuren(concealed, melds, profile, context.winning_tile)) {
    const bool pure = is_junsei_chuuren(concealed, context.winning_tile);
    add_yakuman(result, pure ? Yaku::JunseiChuurenPoutou : Yaku::ChuurenPoutou,
                !profile.mahjax && pure ? 2 : 1);
  }

  if (result.yakuman_multiplier != 0) {
    result.valid = true;
    result.basic_points =
        base_points_for(0, 0, result.yakuman_multiplier, result.limit);
    return result;
  }

  if (context.double_riichi && stats.closed) {
    add_normal(result, Yaku::DoubleRiichi, 2);
  } else if (context.riichi && stats.closed) {
    add_normal(result, Yaku::Riichi, 1);
  }
  if (context.ippatsu && stats.closed &&
      (context.riichi || context.double_riichi)) {
    add_normal(result, Yaku::Ippatsu, 1);
  }
  if (context.method == WinMethod::Tsumo && stats.closed) {
    add_normal(result, Yaku::MenzenTsumo, 1);
  }
  if (context.haitei && context.method == WinMethod::Tsumo) {
    add_normal(result, Yaku::Haitei, 1);
  }
  if (context.houtei && context.method == WinMethod::Ron) {
    add_normal(result, Yaku::Houtei, 1);
  }
  if (context.rinshan && context.method == WinMethod::Tsumo) {
    add_normal(result, Yaku::RinshanKaihou, 1);
  }
  if (context.chankan && context.method == WinMethod::Ron) {
    add_normal(result, Yaku::Chankan, 1);
  }
  if (local && context.tsubame_gaeshi && context.method == WinMethod::Ron) {
    add_normal(result, Yaku::TsubameGaeshi, 1);
  }
  if (local && context.kanburi && context.method == WinMethod::Ron) {
    add_normal(result, Yaku::Kanburi, 1);
  }
  if (local && has_shiiaruraotai(decomposition, placement)) {
    add_normal(result, Yaku::Shiiaruraotai, 1);
  }
  if (local && has_uumensai(stats.all_tiles)) {
    add_normal(result, Yaku::Uumensai, 2);
  }
  if (local && has_sanrenkou(stats)) {
    add_normal(result, Yaku::Sanrenkou, 2);
  }
  if (local && has_isshoku_sanjun(stats)) {
    add_normal(result, Yaku::IsshokuSanjun, stats.closed ? 3 : 2);
  }
  if (local && context.method == WinMethod::Tsumo && context.haitei &&
      context.winning_tile == make_tile(Suit::Pin, 1)) {
    add_normal(result, Yaku::Iipinmoyue, 5);
  }
  if (local && context.method == WinMethod::Ron && context.houtei &&
      context.winning_tile == make_tile(Suit::Pin, 9)) {
    add_normal(result, Yaku::Chuupinraoyui, 5);
  }

  const bool pinfu = decomposition.shape == HandShape::Standard &&
                     stats.closed && stats.sequence_count == 4 &&
                     !is_value_tile(decomposition.pair, context) &&
                     placement.wait == WaitShape::Ryanmen;
  if (pinfu) {
    add_normal(result, Yaku::Pinfu, 1);
  }
  if (all_simples(stats.all_tiles) &&
      (stats.closed || profile.allow_open_tanyao)) {
    add_normal(result, Yaku::Tanyao, 1);
  }

  if (decomposition.shape == HandShape::Standard) {
    if (stats.closed && has_ryanpeikou(stats)) {
      add_normal(result, Yaku::Ryanpeikou, 3);
    } else if (stats.closed && has_iipeikou(stats)) {
      add_normal(result, Yaku::Iipeikou, 1);
    }
    if (stats.triplet_types[context.seat_wind] != 0) {
      add_normal(result, Yaku::SeatWind, 1);
    }
    if (stats.triplet_types[context.round_wind] != 0) {
      add_normal(result, Yaku::RoundWind, 1);
    }
    if (stats.triplet_types[kWhite] != 0) {
      add_normal(result, Yaku::WhiteDragon, 1);
    }
    if (stats.triplet_types[kGreen] != 0) {
      add_normal(result, Yaku::GreenDragon, 1);
    }
    if (stats.triplet_types[kRed] != 0) {
      add_normal(result, Yaku::RedDragon, 1);
    }
    if (has_sanshoku_doujun(stats)) {
      add_normal(result, Yaku::SanshokuDoujun, stats.closed ? 2 : 1);
    }
    if (has_ittsu(stats)) {
      add_normal(result, Yaku::Ittsu, stats.closed ? 2 : 1);
    }
    if (has_junchan(decomposition)) {
      add_normal(result, Yaku::Junchan, stats.closed ? 3 : 2);
    } else if (has_chanta(decomposition)) {
      add_normal(result, Yaku::Chanta, stats.closed ? 2 : 1);
    }
    if (stats.sequence_count == 0) {
      add_normal(result, Yaku::Toitoi, 2);
    }
    if (stats.closed_triplet_count >= 3) {
      add_normal(result, Yaku::Sanankou, 2);
    }
    if (has_sanshoku_doukou(stats)) {
      add_normal(result, Yaku::SanshokuDoukou, 2);
    }
    if (stats.quad_count >= 3) {
      add_normal(result, Yaku::Sankantsu, 2);
    }
    if (has_shousangen(stats, decomposition.pair)) {
      add_normal(result, Yaku::Shousangen, 2);
    }
  }
  if (decomposition.shape == HandShape::SevenPairs) {
    add_normal(result, Yaku::Chiitoitsu, 2);
  }
  if (all_terminals_or_honors(stats.all_tiles)) {
    add_normal(result, Yaku::Honroutou, 2);
  }
  if (one_suit && honors) {
    add_normal(result, Yaku::Honitsu, stats.closed ? 3 : 2);
  } else if (one_suit) {
    add_normal(result, Yaku::Chinitsu, stats.closed ? 6 : 5);
  }

  if (context.dora_indicator_count > context.dora_indicators.size() ||
      context.ura_dora_indicator_count > context.ura_dora_indicators.size()) {
    return {};
  }
  std::uint8_t dora = 0;
  for (std::uint8_t index = 0; index < context.dora_indicator_count; ++index) {
    const auto tile = profile.dora_successor(context.dora_indicators[index]);
    if (tile < kTileTypeCount) {
      dora = static_cast<std::uint8_t>(dora + stats.all_tiles[tile]);
    }
  }
  if (dora != 0) {
    add_normal(result, Yaku::Dora, dora, false);
  }
  if (context.riichi || context.double_riichi) {
    std::uint8_t ura = 0;
    for (std::uint8_t index = 0; index < context.ura_dora_indicator_count;
         ++index) {
      const auto tile =
          profile.dora_successor(context.ura_dora_indicators[index]);
      if (tile < kTileTypeCount) {
        ura = static_cast<std::uint8_t>(ura + stats.all_tiles[tile]);
      }
    }
    if (ura != 0) {
      add_normal(result, Yaku::UraDora, ura, false);
    }
  }
  if (context.aka_dora_count != 0) {
    add_normal(result, Yaku::AkaDora, context.aka_dora_count, false);
  }
  if (profile.allow_kita && context.kita_count != 0) {
    add_normal(result, Yaku::Kita, context.kita_count, false);
  }

  if (result.yaku_han == 0) {
    return {};
  }
  result.fu = calculate_fu(decomposition, stats, placement, context, pinfu);
  result.basic_points = base_points_for(result.han, result.fu, 0, result.limit);
  result.valid = true;
  return result;
}

[[nodiscard]] bool is_better(const ScoreResult &candidate,
                             const ScoreResult &best) noexcept {
  if (!candidate.valid) {
    return false;
  }
  if (!best.valid) {
    return true;
  }
  if (candidate.basic_points != best.basic_points) {
    return candidate.basic_points > best.basic_points;
  }
  if (candidate.han != best.han) {
    return candidate.han > best.han;
  }
  return candidate.fu > best.fu;
}

} // namespace

bool ScoreResult::has(Yaku target) const noexcept {
  return std::any_of(
      yaku.begin(), yaku.end(),
      [target](const YakuValue &value) { return value.yaku == target; });
}

RIICHI_DEVICE_CALL ScoreResult Scorer::score(const TileCounts &concealed,
                          std::span<const Meld> melds,
                          const RuleProfile &profile,
                          const ScoreContext &context) noexcept {
  if (context.winning_tile >= kTileTypeCount ||
      concealed[context.winning_tile] == 0 ||
      !is_wind(context.seat_wind) || !is_wind(context.round_wind) ||
      (context.method != WinMethod::Ron && context.method != WinMethod::Tsumo) ||
      context.dora_indicator_count > context.dora_indicators.size() ||
      context.ura_dora_indicator_count > context.ura_dora_indicators.size() ||
      !HandAnalyzer::is_agari(concealed, melds, profile)) {
    return {};
  }

  ScoreResult best{};
  auto consider = [&](const Decomposition &decomposition) {
    if (decomposition.shape != HandShape::Standard) {
      const WinPlacement placeholder{};
      const auto candidate = evaluate_decomposition(
          concealed, melds, profile, context, decomposition, placeholder);
      if (is_better(candidate, best)) {
        best = candidate;
      }
      return;
    }
    const auto placements = HandAnalyzer::winning_tile_placements(
        decomposition, context.winning_tile);
    for (const auto &placement : placements) {
      const auto candidate = evaluate_decomposition(
          concealed, melds, profile, context, decomposition, placement);
      if (is_better(candidate, best)) {
        best = candidate;
      }
    }
  };
#ifdef __CUDACC_RTC__
  HandAnalyzer::visit(concealed, melds, profile, consider);
#else
  for (const auto &d : HandAnalyzer::enumerate(concealed, melds, profile)) {
    consider(d);
  }
#endif
  return best;
}

std::int32_t Scorer::round_up_100(std::int32_t value) noexcept {
  return ((value + 99) / 100) * 100;
}

RIICHI_DEVICE_CALL PaymentResult Scorer::payments(const ScoreResult &score,
                               const RuleProfile &profile, WinMethod method,
                               std::uint8_t winner,
                               std::optional<std::uint8_t> loser,
                               std::uint8_t dealer,
                               std::uint8_t honba) noexcept {
  PaymentResult result{};
  if (!score.valid || profile.player_count < 3 || profile.player_count > 4 ||
      (method != WinMethod::Ron && method != WinMethod::Tsumo) ||
      winner >= profile.player_count ||
      dealer >= profile.player_count) {
    return result;
  }
  if (method == WinMethod::Ron) {
    if (!loser.has_value() || *loser >= profile.player_count ||
        *loser == winner) {
      return result;
    }
    const auto multiplier = winner == dealer ? 6 : 4;
    const auto payment =
        round_up_100(score.basic_points * multiplier) + 300 * honba;
    result.deltas[winner] += payment;
    result.deltas[*loser] -= payment;
    result.valid = true;
    return result;
  }

  std::array<std::int32_t, 4> raw{};
  for (std::uint8_t payer = 0; payer < profile.player_count; ++payer) {
    if (payer == winner) {
      continue;
    }
    const auto multiplier = winner == dealer ? 2 : (payer == dealer ? 2 : 1);
    raw[payer] = score.basic_points * multiplier;
  }
  if (profile.player_count == 3 &&
      profile.tsumo_payment == TsumoPayment::NorthBisection) {
    const auto missing_share =
        winner == dealer ? score.basic_points * 2 : score.basic_points;
    for (std::uint8_t payer = 0; payer < profile.player_count; ++payer) {
      if (payer != winner) {
        raw[payer] += missing_share / 2;
      }
    }
  }
  for (std::uint8_t payer = 0; payer < profile.player_count; ++payer) {
    if (payer == winner) {
      continue;
    }
    const auto payment = round_up_100(raw[payer]) + 100 * honba;
    result.deltas[payer] -= payment;
    result.deltas[winner] += payment;
  }
  result.valid = true;
  return result;
}

} // namespace riichi
