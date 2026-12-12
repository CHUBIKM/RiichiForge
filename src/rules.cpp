#include "riichi/rules.hpp"

namespace riichi {

namespace {

RuleProfile make_base_profile(Variant variant) noexcept {
  RuleProfile profile{};
  profile.variant = variant;
  profile.copies.fill(4);
  profile.red_copies.fill(0);
  return profile;
}

} // namespace

bool RuleProfile::is_valid() const noexcept {
  if ((mahjax && variant != Variant::FourPlayer) ||
      (variant != Variant::FourPlayer && variant != Variant::ThreePlayer) ||
      player_count != (variant == Variant::FourPlayer ? 4 : 3) ||
      dead_wall_tiles != 14 || rinshan_limit > 8 ||
      max_dora_indicators == 0 || max_dora_indicators > 5) {
    return false;
  }
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (copies[type] > 4 || red_copies[type] > copies[type] ||
        red_copies[type] > 1 ||
        (red_copies[type] != 0 && (!is_suited(type) || rank_of(type) != 5))) {
      return false;
    }
  }
  return total_tiles() >= dead_wall_tiles + player_count * 13 + 1;
}

RuleProfile RuleProfile::mahjong_soul_four_player() noexcept {
  auto profile = make_base_profile(Variant::FourPlayer);
  profile.player_count = 4;
  profile.starting_points = 25000;
  profile.return_points = 30000;
  profile.allow_chi = true;
  profile.allow_kita = false;
  profile.kita_can_be_ron = false;
  profile.allow_triple_ron = true;
  profile.tsumo_payment = TsumoPayment::FourPlayerSplit;
  profile.match.length = MatchLength::EastSouth;
  profile.match.uma = {15, 5, -5, -15};
  profile.red_copies[make_tile(Suit::Man, 5)] = 1;
  profile.red_copies[make_tile(Suit::Pin, 5)] = 1;
  profile.red_copies[make_tile(Suit::Sou, 5)] = 1;
  return profile;
}

RuleProfile RuleProfile::mahjax_red_4p() noexcept {
  auto profile = make_base_profile(Variant::FourPlayer);
  profile.red_copies[make_tile(Suit::Man, 5)] = 1;
  profile.red_copies[make_tile(Suit::Pin, 5)] = 1;
  profile.red_copies[make_tile(Suit::Sou, 5)] = 1;
  profile.mahjax = true;
  profile.allow_triple_ron = false;
  profile.allow_kokushi_ankan_chankan = false;
  profile.match.dealer_renchan_priority_on_double_ron = false;
  profile.match.uma = {0, 0, 0, 0};
  return profile;
}

RuleProfile RuleProfile::mahjong_soul_three_player() noexcept {
  auto profile = make_base_profile(Variant::ThreePlayer);
  profile.player_count = 3;
  profile.rinshan_limit = 8;
  profile.starting_points = 35000;
  profile.return_points = 40000;
  profile.allow_chi = false;
  profile.allow_kita = true;
  profile.kita_can_be_ron = true;
  profile.allow_triple_ron = false;
  profile.abortive_four_winds = false;
  profile.abortive_four_riichi = false;
  profile.tsumo_payment = TsumoPayment::TsumoLoss;
  profile.match.length = MatchLength::EastSouth;
  profile.match.uma = {15, 0, -15, 0};

  for (std::uint8_t rank = 2; rank <= 8; ++rank) {
    profile.copies[make_tile(Suit::Man, rank)] = 0;
  }
  profile.red_copies[make_tile(Suit::Pin, 5)] = 1;
  profile.red_copies[make_tile(Suit::Sou, 5)] = 1;
  return profile;
}

bool RuleProfile::sequence_allowed(TileType start) const noexcept {
  if (!is_suited(start) || rank_of(start) > 7) {
    return false;
  }
  return tile_enabled(start) &&
         tile_enabled(static_cast<TileType>(start + 1)) &&
         tile_enabled(static_cast<TileType>(start + 2));
}

TileType RuleProfile::dora_successor(TileType indicator) const noexcept {
  if (!tile_enabled(indicator)) {
    return kInvalidTile;
  }

  if (variant == Variant::ThreePlayer &&
      (indicator == make_tile(Suit::Man, 1) ||
       indicator == make_tile(Suit::Man, 9))) {
    return indicator == make_tile(Suit::Man, 1) ? make_tile(Suit::Man, 9)
                                                : make_tile(Suit::Man, 1);
  }

  if (is_suited(indicator)) {
    const auto rank = rank_of(indicator);
    return make_tile(suit_of(indicator),
                     rank == 9 ? 1 : static_cast<std::uint8_t>(rank + 1));
  }
  if (indicator >= kEast && indicator <= kNorth) {
    return indicator == kNorth ? kEast : static_cast<TileType>(indicator + 1);
  }
  if (indicator >= kWhite && indicator <= kRed) {
    return indicator == kRed ? kWhite : static_cast<TileType>(indicator + 1);
  }
  return kInvalidTile;
}

} // namespace riichi
