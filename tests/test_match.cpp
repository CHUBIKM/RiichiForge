#include <algorithm>

#include "riichi/match.hpp"
#include "test_framework.hpp"

namespace {

using riichi::Match;
using riichi::Phase;
using riichi::RuleProfile;
using riichi::TurnAction;
using riichi::TurnActionKind;

const TurnAction *first_discard(const riichi::TurnActionList &actions) {
  const auto action = std::find_if(
      actions.begin(), actions.end(), [](const TurnAction &candidate) {
        return candidate.kind == TurnActionKind::Discard;
      });
  return action == actions.end() ? nullptr : &*action;
}

bool finish_hand_with_discards(Match &match) {
  auto &game = match.game();
  for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished;
       ++step) {
    if (game.phase() == Phase::Discard) {
      const auto actions = game.legal_turn_actions();
      const auto *discard = first_discard(actions);
      if (discard == nullptr ||
          !game.apply_turn_action(game.current_player(), *discard)) {
        return false;
      }
    } else if (!game.resolve_reactions({})) {
      return false;
    }
  }
  return game.phase() == Phase::Finished;
}

RIICHI_TEST(match_settlement_applies_return_oka_uma_and_seat_tie_break) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  const std::array<std::int32_t, 4> points = {40000, 30000, 20000, 10000};
  const auto settlement = Match::settle(profile, points, 0);

  RIICHI_REQUIRE(settlement.valid);
  RIICHI_REQUIRE_EQ(settlement.oka, 20000);
  RIICHI_REQUIRE_EQ(settlement.placements[0], 0U);
  RIICHI_REQUIRE_EQ(settlement.placements[1], 1U);
  RIICHI_REQUIRE_EQ(settlement.placements[2], 2U);
  RIICHI_REQUIRE_EQ(settlement.placements[3], 3U);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[0], 450);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[1], 50);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[2], -150);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[3], -350);

  const std::array<std::int32_t, 4> tied_points = {30000, 30000, 20000, 20000};
  const auto ties = Match::settle(profile, tied_points, 1);
  RIICHI_REQUIRE_EQ(ties.placements[1], 0U);
  RIICHI_REQUIRE_EQ(ties.placements[0], 1U);
  RIICHI_REQUIRE_EQ(ties.placements[2], 2U);
  RIICHI_REQUIRE_EQ(ties.placements[3], 3U);
}

RIICHI_TEST(sanma_settlement_uses_three_player_oka_and_uma) {
  const auto profile = RuleProfile::mahjong_soul_three_player();
  const std::array<std::int32_t, 4> points = {50000, 40000, 15000, 0};
  const auto settlement = Match::settle(profile, points, 0);

  RIICHI_REQUIRE(settlement.valid);
  RIICHI_REQUIRE_EQ(settlement.oka, 15000);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[0], 400);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[1], 0);
  RIICHI_REQUIRE_EQ(settlement.score_tenths[2], -400);
  RIICHI_REQUIRE_EQ(settlement.placements[3], riichi::kNoPlayer);
}

RIICHI_TEST(
    match_controller_enters_one_extra_wind_and_finishes_with_settlement) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  profile.match.length = riichi::MatchLength::EastOnly;
  profile.return_points = 100000;

  Match match{profile};
  match.reset(9000);
  bool entered_extra_round = false;
  for (std::uint64_t hand = 0; hand < 48 && !match.finished(); ++hand) {
    RIICHI_REQUIRE(finish_hand_with_discards(match));
    RIICHI_REQUIRE(match.advance(9001 + hand));
    entered_extra_round =
        entered_extra_round || (!match.finished() && match.round_index() == 1);
  }

  RIICHI_REQUIRE(entered_extra_round);
  RIICHI_REQUIRE(match.finished());
  RIICHI_REQUIRE(match.settlement().valid);
}

} // namespace

RIICHI_TEST(match_tie_break_keeps_initial_dealer_after_rotation) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  profile.match.length = riichi::MatchLength::EastOnly;
  profile.match.allow_extra_round = false;
  profile.nagashi_mangan = false;
  Match match{profile};
  match.reset(9012, 2);
  bool rotated = false;
  for (std::uint64_t hand = 0; hand < 12 && !match.finished(); ++hand) {
    RIICHI_REQUIRE(finish_hand_with_discards(match));
    rotated = rotated || match.game().dealer() != 2;
    for (std::uint8_t player = 0; player < profile.player_count; ++player) {
      const_cast<riichi::PlayerState &>(match.game().player(player)).points = 25000;
    }
    RIICHI_REQUIRE(match.advance(10000 + hand));
  }
  RIICHI_REQUIRE(rotated);
  RIICHI_REQUIRE(match.finished());
  RIICHI_REQUIRE_EQ(match.settlement().placements[2], 0);
  RIICHI_REQUIRE_EQ(match.settlement().placements[3], 1);
  RIICHI_REQUIRE_EQ(match.settlement().placements[0], 2);
  RIICHI_REQUIRE_EQ(match.settlement().placements[1], 3);
}

RIICHI_TEST(invalid_match_is_inactive) {
  Match match{RuleProfile{}};
  RIICHI_REQUIRE(match.finished());
  RIICHI_REQUIRE(!match.advance(1));
  RIICHI_REQUIRE(!match.settlement().valid);
}
