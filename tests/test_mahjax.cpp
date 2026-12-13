#include "riichi/match.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>

namespace {
using namespace riichi;

PlayerState &hand(Game &g, std::uint8_t p,
                  std::initializer_list<TileType> tiles) {
  auto &s = const_cast<PlayerState &>(g.player(p));
  s.concealed.clear();
  for (const auto t : tiles)
    RIICHI_REQUIRE(s.concealed.push_back(Tile{t}));
  return s;
}

RIICHI_TEST(mahjax_structural_tenpai_does_not_change_soul_inventory_rules) {
  auto mj = RuleProfile::mahjax_red_4p();
  const auto soul = RuleProfile::mahjong_soul_four_player();
  RIICHI_REQUIRE(mj.is_valid() && mj.mahjax && !soul.mahjax);
  RIICHI_REQUIRE(!mj.allow_triple_ron && soul.allow_triple_ron);
  RIICHI_REQUIRE(!mj.allow_kokushi_ankan_chankan &&
                 soul.allow_kokushi_ankan_chankan);
  TileCounts lone{};
  lone[5] = 1;
  std::array<Meld, 4> melds{};
  for (std::uint8_t i = 0; i < 4; ++i)
    melds[i] = {MeldKind::Triplet, TileType(5 + i), true};
  RIICHI_REQUIRE(HandAnalyzer::is_tenpai(lone, melds, mj));
  RIICHI_REQUIRE(!HandAnalyzer::is_tenpai(lone, melds, soul));
}

RIICHI_TEST(mahjax_tied_match_uses_initial_dealer_without_oka_or_uma) {
  const auto settlement = Match::settle(RuleProfile::mahjax_red_4p(),
                                        {25000, 25000, 25000, 25000}, 2);
  RIICHI_REQUIRE(settlement.valid);
  RIICHI_REQUIRE_EQ(settlement.oka, 0);
  for (std::uint8_t p = 0; p < 4; ++p) {
    RIICHI_REQUIRE_EQ(settlement.score_tenths[p], 0);
    RIICHI_REQUIRE_EQ(settlement.placements[p], (p + 2) % 4);
  }
}

RIICHI_TEST(mahjax_riichi_debit_waits_for_the_response_window) {
  Game g(RuleProfile::mahjax_red_4p());
  g.reset_match(47);
  hand(g, 0, {0, 1, 2, 9, 10, 11, 18, 19, 20, 31, 31, 31, 32, 33});
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::RiichiDiscard, {33}}));
  RIICHI_REQUIRE(g.declaring_riichi() && !g.player(0).riichi);
  RIICHI_REQUIRE_EQ(g.player(0).points, 25000);
  RIICHI_REQUIRE(g.resolve_reactions({}));
  RIICHI_REQUIRE(g.player(0).riichi && g.player(0).double_riichi);
  RIICHI_REQUIRE_EQ(g.player(0).points, 24000);
  RIICHI_REQUIRE_EQ(g.riichi_sticks(), 1);
}

RIICHI_TEST(mahjax_red_call_choices_consume_exactly_the_selected_five) {
  for (bool pon : {false, true})
    for (bool red : {false, true}) {
      Game g(RuleProfile::mahjax_red_4p());
      g.reset_match(41);
      const TileType called = pon ? 4 : 3;
      hand(g, 0, {0, 1, 2, 9, 10, 11, 18, 19, 20, 31, 31, 31, 32, called});
      auto &s = hand(g, 1, {4, 4, 5, 12, 13, 14, 18, 19, 20, 26, 27, 28});
      RIICHI_REQUIRE(s.concealed.push_back({4, true}));
      RIICHI_REQUIRE(
          g.apply_turn_action(0, {TurnActionKind::Discard, {called}}));
      auto legal = g.legal_reactions(1);
      const Reaction choice{1, pon ? ReactionKind::Pon : ReactionKind::Chi,
                            pon ? kInvalidTile : called, red};
      RIICHI_REQUIRE(std::find(legal.begin(), legal.end(), choice) !=
                     legal.end());
      RIICHI_REQUIRE(g.resolve_reactions({&choice, 1}));
      RIICHI_REQUIRE_EQ(s.melds[0].red_count, int(red));
      RIICHI_REQUIRE_EQ(
          std::count(s.concealed.begin(), s.concealed.end(), Tile{4, true}),
          int(!red));
    }
}

RIICHI_TEST(mahjax_three_ron_is_abortive_without_riichi_charge) {
  Game g(RuleProfile::mahjax_red_4p());
  g.reset_match(2);
  hand(g, 0, {0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 27, 27, 30, 33});
  std::array<Reaction, 3> ron{};
  for (std::uint8_t p = 1; p < 4; ++p) {
    const auto honor = TileType(27 + p);
    hand(g, p, {0, 1, 2, 9, 10, 11, 18, 19, 20, honor, honor, honor, 33});
    ron[p - 1] = {p, ReactionKind::Ron};
  }
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::RiichiDiscard, {33}}));
  RIICHI_REQUIRE(g.resolve_reactions(ron));
  RIICHI_REQUIRE(g.result().reason == EndReason::TripleRon);
  RIICHI_REQUIRE(g.declaring_riichi());
  RIICHI_REQUIRE(!g.player(0).riichi);
  RIICHI_REQUIRE_EQ(g.riichi_sticks(), 0);
  for (std::uint8_t p = 0; p < 4; ++p)
    RIICHI_REQUIRE_EQ(g.player(p).points, 25000);
  RIICHI_REQUIRE(g.start_next_hand(3));
  RIICHI_REQUIRE(!g.declaring_riichi());
}

RIICHI_TEST(mahjax_closed_kan_does_not_set_missed_ron_furiten) {
  Game g(RuleProfile::mahjax_red_4p());
  g.reset_match(36);
  hand(g, 0, {9, 9, 9, 9, 12, 13, 14, 18, 19, 20, 27, 27, 27, 30});
  auto &waiting = hand(g, 3, {6, 6, 6, 10, 11, 13, 14, 15, 23, 23, 23, 24, 24});
  waiting.riichi = true;
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::ClosedKan, {9}}));
  RIICHI_REQUIRE_EQ(g.legal_reactions(3).size(), 1u);
  RIICHI_REQUIRE(g.resolve_reactions({}));
  RIICHI_REQUIRE(!waiting.riichi_furiten);
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::Discard, {12}}));
  const Reaction ron{3, ReactionKind::Ron};
  RIICHI_REQUIRE(g.resolve_reactions({&ron, 1}));
  RIICHI_REQUIRE(g.result().reason == EndReason::Ron);
}

RIICHI_TEST(mahjax_added_kan_ippatsu_ends_only_after_robbery_window) {
  int without = 0;
  for (int mode = 0; mode < 3; ++mode) {
    Game g(RuleProfile::mahjax_red_4p());
    g.reset_match(36);
    auto &source = hand(g, 0, {3, 6, 7, 9, 10, 11, 18, 19, 20, 27, 30});
    RIICHI_REQUIRE(source.melds.push_back({MeldKind::Triplet, 3, true}));
    auto &waiting = hand(g, 1, {1, 2, 10, 11, 12, 23, 24, 25, 32, 32, 28, 28, 28});
    waiting.riichi = true;
    waiting.ippatsu_active = mode != 0;
    RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::AddedKan, {3}}));
    if (mode == 2) {
      RIICHI_REQUIRE(g.resolve_reactions({}));
      RIICHI_REQUIRE(!waiting.ippatsu_active);
      RIICHI_REQUIRE(g.draw_source() == DrawSource::Rinshan);
    } else {
      const Reaction ron{1, ReactionKind::Ron};
      RIICHI_REQUIRE(g.resolve_reactions({&ron, 1}));
      RIICHI_REQUIRE(g.result().reason == EndReason::Ron);
      if (mode == 0)
        without = g.result().win_han[1];
      else
        RIICHI_REQUIRE_EQ(g.result().win_han[1], without + 1);
    }
  }
}

RIICHI_TEST(mahjax_four_kans_by_one_seat_still_allow_calls_on_other_seats) {
  Game g(RuleProfile::mahjax_red_4p());
  g.reset_match(36);
  // A single owner has all four kans. After their discard, another seat
  // discards a tile on which the next player can pon but cannot kan.
  for (TileType t : {TileType(0), TileType(9), TileType(18), TileType(27)}) {
    if (t == 0) hand(g, 0, {0, 0, 0, 0, 9, 9, 9, 18, 18, 18, 27, 27, 27, 30});
    if (t == 9) hand(g, 0, {9, 9, 9, 9, 18, 18, 18, 27, 27, 27, 30});
    if (t == 18) hand(g, 0, {18, 18, 18, 18, 27, 27, 27, 30});
    if (t == 27) hand(g, 0, {27, 27, 27, 27, 30});
    RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::ClosedKan, {t}}));
    RIICHI_REQUIRE(g.resolve_reactions({}));
  }
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::Discard, {30}}));
  RIICHI_REQUIRE(g.resolve_reactions({}));
  hand(g, 1, {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 31});
  hand(g, 2, {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 31, 31, 31});
  RIICHI_REQUIRE(g.apply_turn_action(1, {TurnActionKind::Discard, {31}}));
  const auto choices = g.legal_reactions(2);
  RIICHI_REQUIRE(std::any_of(choices.begin(), choices.end(),
                            [](auto a) { return a.kind == ReactionKind::Pon; }));
  RIICHI_REQUIRE(std::none_of(choices.begin(), choices.end(),
                             [](auto a) { return a.kind == ReactionKind::OpenKan; }));
}

RIICHI_TEST(mahjax_last_discard_after_rinshan_allows_houtei) {
  for (const int remaining : {1, 2}) {
    Game g(RuleProfile::mahjax_red_4p());
    g.reset_match(139);
    auto &wall = const_cast<Wall &>(g.wall());
    while (wall.live_tiles_remaining() > remaining)
      RIICHI_REQUIRE(wall.draw_live().has_value());
    hand(g, 0, {3, 6, 7, 9, 10, 11, 18, 19, 20, 27, 30, 30, 30, 30});
    auto &waiting = hand(g, 1, {1, 2, 10, 11, 12, 23, 24, 25, 32, 32});
    RIICHI_REQUIRE(waiting.melds.push_back({MeldKind::Triplet, 29, true}));
    RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::ClosedKan, {30}}));
    RIICHI_REQUIRE(g.resolve_reactions({}));
    RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::Discard, {3}}));
    const Reaction ron{1, ReactionKind::Ron};
    RIICHI_REQUIRE_EQ(g.resolve_reactions({&ron, 1}), remaining == 1);
  }
}

RIICHI_TEST(mahjax_pao_splits_ron_with_source_of_last_dragon_set) {
  Game g(RuleProfile::mahjax_red_4p());
  g.reset_match(3);
  hand(g, 0, {6, 7, 8, 9, 10, 11, 18, 19, 20, 27, 27, 27, 30, 33});
  auto &s = hand(g, 1, {0, 1, 2, 3, 4, 33, 33});
  RIICHI_REQUIRE(s.melds.push_back({MeldKind::Triplet, 31, true}));
  RIICHI_REQUIRE(s.melds.push_back({MeldKind::Triplet, 32, true}));
  RIICHI_REQUIRE(g.apply_turn_action(0, {TurnActionKind::Discard, {33}}));
  const Reaction pon{1, ReactionKind::Pon};
  RIICHI_REQUIRE(g.resolve_reactions({&pon, 1}));
  RIICHI_REQUIRE_EQ(s.pao_from, 0);
  RIICHI_REQUIRE(g.apply_turn_action(1, {TurnActionKind::Discard, {4}}));
  RIICHI_REQUIRE(g.resolve_reactions({}));
  hand(g, 2, {3, 7, 8, 9, 10, 11, 18, 19, 20, 28, 28, 28, 30, 25});
  RIICHI_REQUIRE(g.apply_turn_action(2, {TurnActionKind::Discard, {3}}));
  const Reaction ron{1, ReactionKind::Ron};
  RIICHI_REQUIRE(g.resolve_reactions({&ron, 1}));
  RIICHI_REQUIRE_EQ(g.player(0).points, 9000);
  RIICHI_REQUIRE_EQ(g.player(1).points, 57000);
  RIICHI_REQUIRE_EQ(g.player(2).points, 9000);
  RIICHI_REQUIRE_EQ(g.player(3).points, 25000);
}
} // namespace
