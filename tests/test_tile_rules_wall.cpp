#include <array>

#include "riichi/rules.hpp"
#include "riichi/tile.hpp"
#include "riichi/wall.hpp"
#include "test_framework.hpp"

namespace {

using riichi::kTileTypeCount;
using riichi::make_tile;
using riichi::RuleProfile;
using riichi::Suit;
using riichi::Tile;
using riichi::TileType;
using riichi::Wall;

RIICHI_TEST(four_player_profile_matches_standard_tile_inventory) {
  const auto profile = RuleProfile::mahjong_soul_four_player();

  RIICHI_REQUIRE_EQ(profile.player_count, 4);
  RIICHI_REQUIRE_EQ(profile.total_tiles(), 136);
  RIICHI_REQUIRE(profile.allow_chi);
  RIICHI_REQUIRE(!profile.allow_kita);
  RIICHI_REQUIRE(profile.prohibit_kuikae);
  RIICHI_REQUIRE(!profile.enable_local_yaku);
  RIICHI_REQUIRE_EQ(profile.match.scheduled_rounds(), 2U);
  RIICHI_REQUIRE_EQ(profile.match.uma[0], 15);
  RIICHI_REQUIRE_EQ(profile.match.uma[3], -15);
  RIICHI_REQUIRE_EQ(profile.red_copies[make_tile(Suit::Man, 5)], 1);
  RIICHI_REQUIRE_EQ(profile.red_copies[make_tile(Suit::Pin, 5)], 1);
  RIICHI_REQUIRE_EQ(profile.red_copies[make_tile(Suit::Sou, 5)], 1);
  RIICHI_REQUIRE(profile.sequence_allowed(make_tile(Suit::Man, 7)));
  RIICHI_REQUIRE(!profile.sequence_allowed(make_tile(Suit::Man, 8)));
}

RIICHI_TEST(three_player_profile_removes_middle_manzu_and_enables_kita) {
  const auto profile = RuleProfile::mahjong_soul_three_player();

  RIICHI_REQUIRE_EQ(profile.player_count, 3);
  RIICHI_REQUIRE_EQ(profile.total_tiles(), 108);
  RIICHI_REQUIRE(!profile.allow_chi);
  RIICHI_REQUIRE(profile.allow_kita);
  RIICHI_REQUIRE_EQ(profile.rinshan_limit, 8);
  RIICHI_REQUIRE_EQ(profile.match.uma[0], 15);
  RIICHI_REQUIRE_EQ(profile.match.uma[1], 0);
  RIICHI_REQUIRE_EQ(profile.match.uma[2], -15);
  for (std::uint8_t rank = 2; rank <= 8; ++rank) {
    RIICHI_REQUIRE(!profile.tile_enabled(make_tile(Suit::Man, rank)));
  }
  RIICHI_REQUIRE(profile.tile_enabled(make_tile(Suit::Man, 1)));
  RIICHI_REQUIRE(profile.tile_enabled(make_tile(Suit::Man, 9)));
  RIICHI_REQUIRE(!profile.sequence_allowed(make_tile(Suit::Man, 1)));
}

RIICHI_TEST(dora_cycles_obey_four_player_and_sanma_manzu_rules) {
  const auto four_player = RuleProfile::mahjong_soul_four_player();
  const auto three_player = RuleProfile::mahjong_soul_three_player();

  RIICHI_REQUIRE_EQ(four_player.dora_successor(make_tile(Suit::Man, 9)),
                    make_tile(Suit::Man, 1));
  RIICHI_REQUIRE_EQ(three_player.dora_successor(make_tile(Suit::Man, 1)),
                    make_tile(Suit::Man, 9));
  RIICHI_REQUIRE_EQ(three_player.dora_successor(make_tile(Suit::Man, 9)),
                    make_tile(Suit::Man, 1));
  RIICHI_REQUIRE_EQ(three_player.dora_successor(riichi::kNorth), riichi::kEast);
  RIICHI_REQUIRE_EQ(three_player.dora_successor(riichi::kRed), riichi::kWhite);
}

RIICHI_TEST(wall_is_seed_deterministic_and_preserves_physical_tile_inventory) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  Wall first;
  Wall second;
  first.reset(profile, 0xC0FFEEULL);
  second.reset(profile, 0xC0FFEEULL);

  std::array<std::uint8_t, kTileTypeCount> counts{};
  std::uint8_t red_tiles = 0;
  for (std::uint8_t draw = 0; draw < 32; ++draw) {
    const auto left = first.draw_live();
    const auto right = second.draw_live();
    RIICHI_REQUIRE(left.has_value());
    RIICHI_REQUIRE(right.has_value());
    RIICHI_REQUIRE_EQ(*left, *right);
    ++counts[left->type];
    red_tiles = static_cast<std::uint8_t>(red_tiles + (left->red ? 1 : 0));
  }

  RIICHI_REQUIRE_EQ(first.tile_count(), 136);
  RIICHI_REQUIRE_EQ(first.live_tiles_remaining(), 90);
  RIICHI_REQUIRE(red_tiles <= 3);
  for (TileType type = 0; type < kTileTypeCount; ++type) {
    RIICHI_REQUIRE(counts[type] <= 4);
  }
}

RIICHI_TEST(
    sanma_wall_supports_eight_replacement_draws_without_live_wall_overlap) {
  const auto profile = RuleProfile::mahjong_soul_three_player();
  Wall wall;
  wall.reset(profile, 42);

  RIICHI_REQUIRE_EQ(wall.live_tiles_remaining(), 94);
  std::array<bool, kTileTypeCount> excluded_manzu{};
  for (std::uint8_t index = 0; index < profile.rinshan_limit; ++index) {
    const auto tile = wall.draw_replacement();
    RIICHI_REQUIRE(tile.has_value());
    const auto rank = riichi::rank_of(tile->type);
    if (riichi::suit_of(tile->type) == Suit::Man && rank >= 2 && rank <= 8) {
      excluded_manzu[tile->type] = true;
    }
  }

  RIICHI_REQUIRE_EQ(wall.replacement_draws_used(), 8);
  RIICHI_REQUIRE_EQ(wall.live_tiles_remaining(), 86);
  for (const auto seen : excluded_manzu) {
    RIICHI_REQUIRE(!seen);
  }
  RIICHI_REQUIRE(!wall.draw_replacement().has_value());
}

} // namespace

RIICHI_TEST(invalid_rule_profiles_leave_an_empty_safe_wall) {
  const auto standard = RuleProfile::mahjong_soul_four_player();
  RIICHI_REQUIRE(standard.is_valid());
  RIICHI_REQUIRE(RuleProfile::mahjong_soul_three_player().is_valid());
  std::array<RuleProfile, 8> invalid{};
  invalid.fill(standard);
  invalid[0] = RuleProfile{};
  invalid[1].player_count = 255;
  invalid[2].dead_wall_tiles = 1;
  invalid[3].rinshan_limit = 9;
  invalid[4].max_dora_indicators = 6;
  invalid[5].copies.fill(255);
  invalid[6].red_copies[riichi::kEast] = 1;
  invalid[7].copies.fill(1);
  RIICHI_REQUIRE_EQ(invalid[5].total_tiles(), 34U * 255U);
  for (const auto &profile : invalid) {
    RIICHI_REQUIRE(!profile.is_valid());
    Wall wall;
    wall.reset(standard, 123);
    wall.reset(profile, 0);
    RIICHI_REQUIRE_EQ(wall.tile_count(), 0);
    RIICHI_REQUIRE_EQ(wall.live_tiles_remaining(), 0);
    RIICHI_REQUIRE_EQ(wall.visible_dora_count(), 0);
    RIICHI_REQUIRE(!wall.draw_live());
    RIICHI_REQUIRE(!wall.draw_replacement());
    RIICHI_REQUIRE(!wall.reveal_next_dora());
    RIICHI_REQUIRE(!wall.dora_indicator(0).valid());
    RIICHI_REQUIRE(!wall.ura_dora_indicator(0).valid());
  }
}

RIICHI_TEST(training_live_histogram_tracks_live_draws_and_replacement) {
    for (const auto& profile : {riichi::RuleProfile::mahjong_soul_four_player(),
                                riichi::RuleProfile::mahjong_soul_three_player()}) {
        riichi::Wall wall;
        wall.reset(profile, 20261109);
        auto expected = wall.training_live_counts();
        RIICHI_REQUIRE_EQ(riichi::count_tiles(expected), wall.live_tiles_remaining());
        for (int draw = 0; draw < 12; ++draw) {
            const auto tile = wall.draw_live();
            RIICHI_REQUIRE(tile.has_value());
            --expected[tile->type];
            RIICHI_REQUIRE_EQ(wall.training_live_counts(), expected);
        }
        const auto remaining = wall.live_tiles_remaining();
        RIICHI_REQUIRE(wall.draw_replacement().has_value());
        RIICHI_REQUIRE_EQ(riichi::count_tiles(wall.training_live_counts()), remaining-1);
        while (const auto tile = wall.draw_live()) {
            const auto before = riichi::count_tiles(wall.training_live_counts());
            RIICHI_REQUIRE_EQ(before, wall.live_tiles_remaining());
        }
        RIICHI_REQUIRE_EQ(riichi::count_tiles(wall.training_live_counts()), 0);
    }
}
