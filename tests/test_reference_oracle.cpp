#include <algorithm>
#include <array>
#include <random>
#include <span>

#include "riichi/hand.hpp"
#include "test_framework.hpp"

namespace {

using riichi::count_tiles;
using riichi::HandAnalyzer;
using riichi::is_honor;
using riichi::is_suited;
using riichi::is_terminal;
using riichi::kEast;
using riichi::kGreen;
using riichi::kNorth;
using riichi::kRed;
using riichi::kSouth;
using riichi::kTileTypeCount;
using riichi::kWest;
using riichi::kWhite;
using riichi::make_tile;
using riichi::Meld;
using riichi::MeldKind;
using riichi::RuleProfile;
using riichi::Suit;
using riichi::TileCounts;
using riichi::TileType;
using riichi::WaitSet;

constexpr std::array<TileType, 13> kReferenceKokushi = {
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

bool reference_meld_is_valid(const Meld &meld, const RuleProfile &profile) {
  if (!profile.tile_enabled(meld.tile) || meld.red_count > 1) {
    return false;
  }
  return meld.kind != MeldKind::Sequence || profile.sequence_allowed(meld.tile);
}

std::uint8_t reference_combined_count(TileType target,
                                      const TileCounts &concealed,
                                      std::span<const Meld> melds) {
  auto total = concealed[target];
  for (const auto &meld : melds) {
    if (meld.kind == MeldKind::Sequence) {
      if (target >= meld.tile && target <= meld.tile + 2 &&
          riichi::same_suit(target, meld.tile)) {
        ++total;
      }
    } else if (meld.tile == target) {
      total = static_cast<std::uint8_t>(total +
                                        (meld.kind == MeldKind::Quad ? 4 : 3));
    }
  }
  return total;
}

bool reference_inventory_valid(const TileCounts &concealed,
                               std::span<const Meld> melds,
                               const RuleProfile &profile) {
  if (melds.size() > 4) {
    return false;
  }
  for (const auto &meld : melds) {
    if (!reference_meld_is_valid(meld, profile)) {
      return false;
    }
  }
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (reference_combined_count(type, concealed, melds) >
        profile.copies[type]) {
      return false;
    }
  }
  return true;
}

bool reference_kokushi(const TileCounts &counts, std::span<const Meld> melds,
                       const RuleProfile &profile) {
  if (!melds.empty() || count_tiles(counts) != 14) {
    return false;
  }
  bool pair = false;
  for (const auto type : kReferenceKokushi) {
    if (!profile.tile_enabled(type) || counts[type] == 0 || counts[type] > 2) {
      return false;
    }
    pair = pair || counts[type] == 2;
  }
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    const bool required =
        std::find(kReferenceKokushi.begin(), kReferenceKokushi.end(), type) !=
        kReferenceKokushi.end();
    if (!required && counts[type] != 0) {
      return false;
    }
  }
  return pair;
}

bool reference_chiitoitsu(const TileCounts &counts,
                          std::span<const Meld> melds) {
  if (!melds.empty() || count_tiles(counts) != 14) {
    return false;
  }
  std::uint8_t pairs = 0;
  for (const auto copies : counts) {
    if (copies == 2) {
      ++pairs;
    } else if (copies != 0) {
      return false;
    }
  }
  return pairs == 7;
}

bool reference_remove_melds(TileCounts &counts, std::uint8_t groups_left,
                            const RuleProfile &profile) {
  TileType last = riichi::kInvalidTile;
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (counts[type] != 0) {
      last = type;
    }
  }
  if (last == riichi::kInvalidTile) {
    return groups_left == 0;
  }
  if (groups_left == 0) {
    return false;
  }

  if (is_suited(last) && riichi::rank_of(last) >= 3) {
    const auto start = static_cast<TileType>(last - 2);
    if (profile.sequence_allowed(start) &&
        counts[start] != 0 &&
        counts[static_cast<TileType>(last - 1)] != 0) {
      --counts[last];
      --counts[static_cast<TileType>(last - 1)];
      --counts[start];
      if (reference_remove_melds(
              counts, static_cast<std::uint8_t>(groups_left - 1), profile)) {
        ++counts[last];
        ++counts[static_cast<TileType>(last - 1)];
        ++counts[start];
        return true;
      }
      ++counts[last];
      ++counts[static_cast<TileType>(last - 1)];
      ++counts[start];
    }
  }
  if (counts[last] >= 3) {
    counts[last] = static_cast<std::uint8_t>(counts[last] - 3);
    if (reference_remove_melds(
            counts, static_cast<std::uint8_t>(groups_left - 1), profile)) {
      counts[last] = static_cast<std::uint8_t>(counts[last] + 3);
      return true;
    }
    counts[last] = static_cast<std::uint8_t>(counts[last] + 3);
  }
  return false;
}

bool reference_standard(const TileCounts &concealed,
                        std::span<const Meld> melds,
                        const RuleProfile &profile) {
  const auto groups_left = static_cast<std::uint8_t>(4 - melds.size());
  const auto expected = static_cast<std::uint8_t>(2 + 3 * groups_left);
  if (count_tiles(concealed) != expected) {
    return false;
  }
  for (TileType pair = 0; pair < kTileTypeCount; ++pair) {
    if (concealed[pair] < 2) {
      continue;
    }
    auto remainder = concealed;
    remainder[pair] = static_cast<std::uint8_t>(remainder[pair] - 2);
    if (reference_remove_melds(remainder, groups_left, profile)) {
      return true;
    }
  }
  return false;
}

bool reference_is_agari(const TileCounts &concealed,
                        std::span<const Meld> melds,
                        const RuleProfile &profile) {
  return reference_inventory_valid(concealed, melds, profile) &&
         (reference_kokushi(concealed, melds, profile) ||
          reference_chiitoitsu(concealed, melds) ||
          reference_standard(concealed, melds, profile));
}

WaitSet reference_waits(const TileCounts &concealed,
                        std::span<const Meld> melds,
                        const RuleProfile &profile) {
  WaitSet waits;
  if (!reference_inventory_valid(concealed, melds, profile)) {
    return waits;
  }
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    if (!profile.tile_enabled(type) ||
        reference_combined_count(type, concealed, melds) >=
            profile.copies[type]) {
      continue;
    }
    auto completed = concealed;
    ++completed[type];
    if (reference_is_agari(completed, melds, profile)) {
      waits.set(type);
    }
  }
  return waits;
}

TileCounts random_counts(const RuleProfile &profile, std::uint8_t amount,
                         std::mt19937_64 &random) {
  TileCounts result{};
  std::uniform_int_distribution<int> tile_distribution(
      0, static_cast<int>(kTileTypeCount - 1));
  for (std::uint8_t drawn = 0; drawn < amount;) {
    const auto type = static_cast<TileType>(tile_distribution(random));
    if (!profile.tile_enabled(type) || result[type] >= profile.copies[type]) {
      continue;
    }
    ++result[type];
    ++drawn;
  }
  return result;
}

RIICHI_TEST(
    reference_oracle_matches_hand_solver_on_random_legal_hands_and_waits) {
  std::mt19937_64 random{0xBADC0FFEEULL};
  for (const auto &profile : {RuleProfile::mahjong_soul_four_player(),
                              RuleProfile::mahjong_soul_three_player()}) {
    for (std::uint16_t sample = 0; sample < 1024; ++sample) {
      const auto hand = random_counts(profile, 14, random);
      RIICHI_REQUIRE_EQ(HandAnalyzer::is_agari(hand, {}, profile),
                        reference_is_agari(hand, {}, profile));

      const auto tenpai = random_counts(profile, 13, random);
      RIICHI_REQUIRE_EQ(HandAnalyzer::winning_tiles(tenpai, {}, profile),
                        reference_waits(tenpai, {}, profile));
    }
  }
}

RIICHI_TEST(reference_oracle_rejects_a_sequence_with_missing_start) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  TileCounts counts{};
  counts[make_tile(Suit::Man, 2)] = 1;
  counts[make_tile(Suit::Man, 3)] = 1;
  const auto original = counts;
  RIICHI_REQUIRE(!reference_remove_melds(counts, 1, profile));
  RIICHI_REQUIRE_EQ(counts, original);
  counts[make_tile(Suit::Man, 1)] = 1;
  RIICHI_REQUIRE(reference_remove_melds(counts, 1, profile));
}

} // namespace
