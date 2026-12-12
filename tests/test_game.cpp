#include <algorithm>
#include <array>
#include <atomic>
#include <thread>

#include "riichi/game.hpp"
#include "test_framework.hpp"

namespace {

using riichi::EndReason;
using riichi::Game;
using riichi::Phase;
using riichi::Reaction;
using riichi::ReactionKind;
using riichi::RuleProfile;
using riichi::TurnAction;
using riichi::TurnActionKind;

const TurnAction *first_discard(const riichi::TurnActionList &actions) {
  for (const auto &action : actions) {
    if (action.kind == TurnActionKind::Discard) {
      return &action;
    }
  }
  return nullptr;
}

bool has_discard_of_type(const riichi::TurnActionList &actions,
                         riichi::TileType type) {
  return std::any_of(actions.begin(), actions.end(),
                     [type](const TurnAction &action) {
                       return action.kind == TurnActionKind::Discard &&
                              action.tile.type == type;
                     });
}

EndReason run_discard_only_hand(const RuleProfile &profile,
                                std::uint64_t seed) {
  Game game{profile};
  game.reset_match(seed);
  for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished;
       ++step) {
    if (game.phase() == Phase::Discard) {
      const auto actions = game.legal_turn_actions();
      const auto *discard = first_discard(actions);
      if (discard == nullptr ||
          !game.apply_turn_action(game.current_player(), *discard)) {
        return EndReason::None;
      }
    } else if (game.phase() == Phase::Reaction) {
      if (!game.resolve_reactions({})) {
        return EndReason::None;
      }
    }
  }
  return game.phase() == Phase::Finished ? game.result().reason
                                         : EndReason::None;
}

struct AggressiveStats {
  bool completed = false;
  std::uint32_t chi = 0;
  std::uint32_t pon = 0;
  std::uint32_t kan = 0;
  std::uint32_t kita = 0;
  std::uint32_t riichi = 0;
  std::uint32_t ron_or_tsumo = 0;
};

AggressiveStats run_aggressive_hand(const RuleProfile &profile,
                                    std::uint64_t seed) {
  Game game{profile};
  game.reset_match(seed);
  AggressiveStats stats{};
  for (std::uint16_t step = 0; step < 384 && game.phase() != Phase::Finished;
       ++step) {
    if (game.phase() == Phase::Discard) {
      const auto actions = game.legal_turn_actions();
      const TurnAction *selected = nullptr;
      for (const auto kind :
           {TurnActionKind::Tsumo, TurnActionKind::ClosedKan,
            TurnActionKind::AddedKan, TurnActionKind::Kita,
            TurnActionKind::RiichiDiscard, TurnActionKind::NineTerminals,
            TurnActionKind::Discard}) {
        const auto action = std::find_if(actions.begin(), actions.end(),
                                         [kind](const TurnAction &candidate) {
                                           return candidate.kind == kind;
                                         });
        if (action != actions.end()) {
          selected = &*action;
          break;
        }
      }
      if (selected == nullptr ||
          !game.apply_turn_action(game.current_player(), *selected)) {
        return stats;
      }
      if (selected->kind == TurnActionKind::ClosedKan ||
          selected->kind == TurnActionKind::AddedKan) {
        ++stats.kan;
      } else if (selected->kind == TurnActionKind::Kita) {
        ++stats.kita;
      } else if (selected->kind == TurnActionKind::RiichiDiscard) {
        ++stats.riichi;
      } else if (selected->kind == TurnActionKind::Tsumo) {
        ++stats.ron_or_tsumo;
      }
      continue;
    }

    riichi::FixedVector<Reaction, 3> reactions;
    for (std::uint8_t player = 0; player < profile.player_count; ++player) {
      if (player == game.current_player()) {
        continue;
      }
      const auto options = game.legal_reactions(player);
      const Reaction *selected = nullptr;
      for (const auto kind :
           {riichi::ReactionKind::Ron, riichi::ReactionKind::OpenKan,
            riichi::ReactionKind::Pon, riichi::ReactionKind::Chi,
            riichi::ReactionKind::Pass}) {
        const auto reaction = std::find_if(options.begin(), options.end(),
                                           [kind](const Reaction &candidate) {
                                             return candidate.kind == kind;
                                           });
        if (reaction != options.end()) {
          selected = &*reaction;
          break;
        }
      }
      if (selected == nullptr || !reactions.push_back(*selected)) {
        return stats;
      }
      if (selected->kind == riichi::ReactionKind::Chi) {
        ++stats.chi;
      } else if (selected->kind == riichi::ReactionKind::Pon) {
        ++stats.pon;
      } else if (selected->kind == riichi::ReactionKind::OpenKan) {
        ++stats.kan;
      } else if (selected->kind == riichi::ReactionKind::Ron) {
        ++stats.ron_or_tsumo;
      }
    }
    if (!game.resolve_reactions(reactions.span())) {
      return stats;
    }
  }
  stats.completed = game.phase() == Phase::Finished;
  return stats;
}

RIICHI_TEST(
    game_deals_correct_hand_sizes_and_advances_after_unclaimed_discard) {
  Game game{RuleProfile::mahjong_soul_four_player()};
  game.reset_match(1234, 0);

  RIICHI_REQUIRE_EQ(game.phase(), Phase::Discard);
  RIICHI_REQUIRE_EQ(game.current_player(), 0);
  RIICHI_REQUIRE_EQ(game.player(0).concealed.size(), 14U);
  RIICHI_REQUIRE_EQ(game.player(1).concealed.size(), 13U);
  RIICHI_REQUIRE_EQ(game.player(2).concealed.size(), 13U);
  RIICHI_REQUIRE_EQ(game.player(3).concealed.size(), 13U);
  RIICHI_REQUIRE_EQ(game.wall().live_tiles_remaining(), 69);

  const auto actions = game.legal_turn_actions();
  const auto *discard = first_discard(actions);
  RIICHI_REQUIRE(discard != nullptr);
  RIICHI_REQUIRE(game.apply_turn_action(0, *discard));
  RIICHI_REQUIRE_EQ(game.phase(), Phase::Reaction);
  const std::array<Reaction, 1> invalid_reaction = {Reaction{.player = 0}};
  RIICHI_REQUIRE(!game.resolve_reactions(invalid_reaction));
  RIICHI_REQUIRE(game.resolve_reactions({}));
  RIICHI_REQUIRE_EQ(game.phase(), Phase::Discard);
  RIICHI_REQUIRE_EQ(game.current_player(), 1);
  RIICHI_REQUIRE_EQ(game.player(1).concealed.size(), 14U);
}

RIICHI_TEST(sanma_kita_moves_north_outside_hand_and_draws_from_rinshan) {
  const auto profile = RuleProfile::mahjong_soul_three_player();
  bool exercised = false;
  for (std::uint64_t seed = 0; seed < 128 && !exercised; ++seed) {
    Game game{profile};
    game.reset_match(seed);
    const auto actions = game.legal_turn_actions();
    for (const auto &action : actions) {
      if (action.kind != TurnActionKind::Kita) {
        continue;
      }
      const auto player = game.current_player();
      const auto before_count = game.player(player).concealed.size();
      RIICHI_REQUIRE(game.apply_turn_action(player, action));
      RIICHI_REQUIRE_EQ(game.phase(), Phase::Reaction);
      RIICHI_REQUIRE(game.resolve_reactions({}));
      RIICHI_REQUIRE_EQ(game.phase(), Phase::Discard);
      RIICHI_REQUIRE_EQ(game.current_player(), player);
      RIICHI_REQUIRE_EQ(game.player(player).kita_count, 1);
      RIICHI_REQUIRE_EQ(game.player(player).concealed.size(), before_count);
      RIICHI_REQUIRE_EQ(game.wall().replacement_draws_used(), 1);
      RIICHI_REQUIRE_EQ(game.draw_source(), riichi::DrawSource::Rinshan);
      exercised = true;
      break;
    }
  }
  RIICHI_REQUIRE(exercised);
}

RIICHI_TEST(
    completed_hand_can_advance_to_the_next_round_without_reinitializing_match_points) {
  Game game{RuleProfile::mahjong_soul_four_player()};
  game.reset_match(7788, 0, riichi::kEast);
  for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished;
       ++step) {
    if (game.phase() == Phase::Discard) {
      const auto actions = game.legal_turn_actions();
      const auto *discard = first_discard(actions);
      RIICHI_REQUIRE(discard != nullptr);
      RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
    } else {
      RIICHI_REQUIRE(game.resolve_reactions({}));
    }
  }
  RIICHI_REQUIRE_EQ(game.phase(), Phase::Finished);
  const auto previous_dealer = game.dealer();
  const auto dealer_continues = game.result().dealer_continues;
  const auto previous_honba = game.honba();
  const bool exhaustive_draw = game.result().reason == EndReason::ExhaustiveDraw;
  RIICHI_REQUIRE(game.start_next_hand(7789));
  RIICHI_REQUIRE_EQ(game.phase(), Phase::Discard);
  RIICHI_REQUIRE_EQ(game.dealer(),
                    dealer_continues
                        ? previous_dealer
                        : static_cast<std::uint8_t>((previous_dealer + 1) % 4));
  RIICHI_REQUIRE_EQ(
      game.honba(),
      dealer_continues || exhaustive_draw
          ? static_cast<std::uint8_t>(previous_honba + 1)
          : 0);
}

RIICHI_TEST(independent_games_advance_concurrently_without_shared_state) {
  constexpr std::uint8_t kWorkers = 6;
  constexpr std::uint8_t kHandsPerWorker = 24;
  std::atomic<std::uint32_t> completed{0};
  std::atomic<bool> failed{false};
  std::array<std::thread, kWorkers> workers;

  for (std::uint8_t worker = 0; worker < kWorkers; ++worker) {
    workers[worker] = std::thread([worker, &completed, &failed] {
      const auto profile = worker % 2 == 0
                               ? RuleProfile::mahjong_soul_four_player()
                               : RuleProfile::mahjong_soul_three_player();
      for (std::uint8_t hand = 0; hand < kHandsPerWorker; ++hand) {
        const auto reason = run_discard_only_hand(
            profile, static_cast<std::uint64_t>(worker) * 1000U + hand);
        if (reason == EndReason::None) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        completed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }

  RIICHI_REQUIRE(!failed.load(std::memory_order_relaxed));
  RIICHI_REQUIRE_EQ(completed.load(std::memory_order_relaxed),
                    kWorkers * kHandsPerWorker);
}

RIICHI_TEST(legal_action_fuzz_exercises_calls_kans_kita_and_win_resolution) {
  AggressiveStats aggregate{};
  for (const auto &profile : {RuleProfile::mahjong_soul_four_player(),
                              RuleProfile::mahjong_soul_three_player()}) {
    for (std::uint64_t seed = 0; seed < 240; ++seed) {
      const auto stats = run_aggressive_hand(profile, 100000U + seed);
      RIICHI_REQUIRE(stats.completed);
      aggregate.chi += stats.chi;
      aggregate.pon += stats.pon;
      aggregate.kan += stats.kan;
      aggregate.kita += stats.kita;
      aggregate.riichi += stats.riichi;
      aggregate.ron_or_tsumo += stats.ron_or_tsumo;
    }
  }
  RIICHI_REQUIRE(aggregate.chi + aggregate.pon > 0);
  RIICHI_REQUIRE(aggregate.kan > 0);
  RIICHI_REQUIRE(aggregate.kita > 0);
  RIICHI_REQUIRE(aggregate.riichi > 0);
  RIICHI_REQUIRE(aggregate.ron_or_tsumo > 0);
}

RIICHI_TEST(
    kuikae_blocks_called_tiles_and_chi_alternative_ends_for_one_discard) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  bool chi_exercised = false;
  for (std::uint64_t seed = 0; seed < 1024 && !chi_exercised; ++seed) {
    Game game{profile};
    game.reset_match(200000 + seed);
    for (std::uint16_t step = 0;
         step < 256 && !chi_exercised && game.phase() != Phase::Finished;
         ++step) {
      if (game.phase() == Phase::Discard) {
        const auto actions = game.legal_turn_actions();
        const auto *discard = first_discard(actions);
        RIICHI_REQUIRE(discard != nullptr);
        RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
        continue;
      }

      const auto called = game.pending_tile();
      RIICHI_REQUIRE(called.has_value());
      const auto claimant = static_cast<std::uint8_t>(
          (game.current_player() + 1) % profile.player_count);
      const auto reactions = game.legal_reactions(claimant);
      const auto chi = std::find_if(reactions.begin(), reactions.end(),
                                    [](const Reaction &reaction) {
                                      return reaction.kind == ReactionKind::Chi;
                                    });
      if (chi == reactions.end()) {
        RIICHI_REQUIRE(game.resolve_reactions({}));
        continue;
      }

      const auto selected = *chi;
      RIICHI_REQUIRE(
          game.resolve_reactions(std::span<const Reaction>{&selected, 1}));
      RIICHI_REQUIRE_EQ(game.current_player(), claimant);
      RIICHI_REQUIRE(game.is_kuikae_discard_forbidden(called->type));

      std::array<bool, riichi::kTileTypeCount> forbidden{};
      forbidden[called->type] = true;
      const auto start_rank = riichi::rank_of(selected.chi_start);
      if (called->type == selected.chi_start + 2 && start_rank > 1) {
        forbidden[static_cast<riichi::TileType>(selected.chi_start - 1)] = true;
      }
      if (called->type == selected.chi_start && start_rank < 7) {
        forbidden[static_cast<riichi::TileType>(selected.chi_start + 3)] = true;
      }

      const auto actions = game.legal_turn_actions();
      for (riichi::TileType type = 0; type < riichi::kTileTypeCount; ++type) {
        RIICHI_REQUIRE_EQ(game.is_kuikae_discard_forbidden(type), forbidden[type]);
        if (forbidden[type]) {
          RIICHI_REQUIRE(game.is_kuikae_discard_forbidden(type));
          RIICHI_REQUIRE(!has_discard_of_type(actions, type));
        }
      }
      const auto *discard = first_discard(actions);
      RIICHI_REQUIRE(discard != nullptr);
      RIICHI_REQUIRE(game.apply_turn_action(claimant, *discard));
      for (riichi::TileType type = 0; type < riichi::kTileTypeCount; ++type) {
        RIICHI_REQUIRE(!game.is_kuikae_discard_forbidden(type));
      }
      chi_exercised = true;
    }
  }
  RIICHI_REQUIRE(chi_exercised);

  bool pon_exercised = false;
  for (std::uint64_t seed = 0; seed < 1024 && !pon_exercised; ++seed) {
    Game game{profile};
    game.reset_match(300000 + seed);
    for (std::uint16_t step = 0;
         step < 256 && !pon_exercised && game.phase() != Phase::Finished;
         ++step) {
      if (game.phase() == Phase::Discard) {
        const auto actions = game.legal_turn_actions();
        const auto *discard = first_discard(actions);
        RIICHI_REQUIRE(discard != nullptr);
        RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
        continue;
      }

      const auto called = game.pending_tile();
      RIICHI_REQUIRE(called.has_value());
      Reaction selected{};
      bool found = false;
      for (std::uint8_t player = 0; player < profile.player_count && !found;
           ++player) {
        if (player == game.current_player()) {
          continue;
        }
        const auto reactions = game.legal_reactions(player);
        const auto pon = std::find_if(
            reactions.begin(), reactions.end(), [](const Reaction &reaction) {
              return reaction.kind == ReactionKind::Pon;
            });
        if (pon != reactions.end()) {
          selected = *pon;
          found = true;
        }
      }
      if (!found) {
        RIICHI_REQUIRE(game.resolve_reactions({}));
        continue;
      }

      RIICHI_REQUIRE(
          game.resolve_reactions(std::span<const Reaction>{&selected, 1}));
      RIICHI_REQUIRE_EQ(game.current_player(), selected.player);
      RIICHI_REQUIRE(game.is_kuikae_discard_forbidden(called->type));
      RIICHI_REQUIRE(
          !has_discard_of_type(game.legal_turn_actions(), called->type));
      pon_exercised = true;
    }
  }
  RIICHI_REQUIRE(pon_exercised);
}

RIICHI_TEST(final_discard_only_allows_pass_or_ron) {
  for (const auto &profile : {RuleProfile::mahjong_soul_four_player(),
                              RuleProfile::mahjong_soul_three_player()}) {
    bool checked = false;
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
      Game game{profile};
      game.reset_match(seed);
      for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished; ++step) {
        if (game.phase() == Phase::Discard) {
          const auto actions = game.legal_turn_actions();
          const auto *discard = first_discard(actions);
          RIICHI_REQUIRE(discard != nullptr);
          RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
        } else {
          if (game.wall().live_tiles_remaining() == 0) {
            checked = true;
            for (std::uint8_t player = 0; player < profile.player_count; ++player) {
              for (const auto &reaction : game.legal_reactions(player)) {
                RIICHI_REQUIRE(reaction.kind == ReactionKind::Pass ||
                               reaction.kind == ReactionKind::Ron);
              }
            }
          }
          RIICHI_REQUIRE(game.resolve_reactions({}));
        }
      }
    }
    RIICHI_REQUIRE(checked);
  }
}

RIICHI_TEST(kita_requires_an_available_replacement_tile) {
  auto profile = RuleProfile::mahjong_soul_three_player();
  profile.rinshan_limit = 0;
  bool north_seen = false;
  for (std::uint64_t seed = 0; seed < 8; ++seed) {
    Game game{profile};
    game.reset_match(seed);
    for (const auto tile : game.player(game.current_player()).concealed) {
      north_seen = north_seen || tile.type == riichi::kNorth;
    }
    for (const auto &action : game.legal_turn_actions()) {
      RIICHI_REQUIRE(action.kind != TurnActionKind::Kita);
    }
  }
  RIICHI_REQUIRE(north_seen);
}

} // namespace

RIICHI_TEST(invalid_game_profiles_are_inactive) {
  for (const auto count : {0, 5, 255}) {
    auto profile = RuleProfile::mahjong_soul_four_player();
    profile.player_count = static_cast<std::uint8_t>(count);
    Game game{profile};
    RIICHI_REQUIRE_EQ(game.phase(), Phase::Finished);
    RIICHI_REQUIRE_EQ(game.result().reason, EndReason::None);
    RIICHI_REQUIRE(game.legal_turn_actions().empty());
    RIICHI_REQUIRE(!game.start_next_hand(0));
    RIICHI_REQUIRE(!game.start_next_hand(0, 0, riichi::kEast));
  }
}

RIICHI_TEST(ron_on_riichi_declaration_refunds_only_the_new_deposit) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  profile.nagashi_mangan = false;
  Game game{profile};
  const auto discard_type = riichi::make_tile(riichi::Suit::Sou, 7);
  const auto prepare_declarer = [&] {
    auto &state = const_cast<riichi::PlayerState &>(game.player(0));
    state.concealed.clear();
    for (std::uint8_t rank = 1; rank <= 9; ++rank) {
      RIICHI_REQUIRE(state.concealed.push_back({.type = riichi::make_tile(riichi::Suit::Man, rank)}));
    }
    for (std::uint8_t rank = 1; rank <= 3; ++rank) {
      RIICHI_REQUIRE(state.concealed.push_back({.type = riichi::make_tile(riichi::Suit::Pin, rank)}));
    }
    RIICHI_REQUIRE(state.concealed.push_back({.type = riichi::make_tile(riichi::Suit::Sou, 5)}));
    RIICHI_REQUIRE(state.concealed.push_back({.type = discard_type}));
  };
  const TurnAction declaration{.kind = TurnActionKind::RiichiDiscard,
                               .tile = {.type = discard_type}};
  prepare_declarer();
  RIICHI_REQUIRE(game.apply_turn_action(0, declaration));
  RIICHI_REQUIRE(game.resolve_reactions({}));
  // Preserve a genuinely established deposit across an exhaustive draw.
  for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished; ++step) {
    if (game.phase() == Phase::Discard) {
      const auto actions = game.legal_turn_actions();
      const auto *discard = first_discard(actions);
      RIICHI_REQUIRE(discard != nullptr);
      RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
    } else {
      RIICHI_REQUIRE(game.resolve_reactions({}));
    }
  }
  RIICHI_REQUIRE_EQ(game.phase(), Phase::Finished);
  RIICHI_REQUIRE_EQ(game.riichi_sticks(), 1);
  RIICHI_REQUIRE(game.start_next_hand(543));
  RIICHI_REQUIRE_EQ(game.current_player(), 0);
  prepare_declarer();
  auto &winner = const_cast<riichi::PlayerState &>(game.player(1));
  winner.concealed.clear();
  for (const int rank : {2, 3, 4, 4, 5, 6}) {
    RIICHI_REQUIRE(winner.concealed.push_back({.type = riichi::make_tile(riichi::Suit::Pin, static_cast<std::uint8_t>(rank))}));
  }
  for (const int rank : {6, 7, 8, 7}) {
    RIICHI_REQUIRE(winner.concealed.push_back({.type = riichi::make_tile(riichi::Suit::Sou, static_cast<std::uint8_t>(rank))}));
  }
  for (int copy = 0; copy < 3; ++copy) {
    RIICHI_REQUIRE(winner.concealed.push_back({.type = riichi::kWhite}));
  }
  auto completed = riichi::tile_counts(winner.concealed.span());
  ++completed[discard_type];
  riichi::ScoreContext context{};
  context.winning_tile = discard_type;
  context.seat_wind = riichi::kSouth;
  context.dora_indicator_count = 1;
  context.dora_indicators[0] = game.wall().dora_indicator(0).type;
  const auto score = riichi::Scorer::score(completed, {}, profile, context);
  const auto payment = riichi::Scorer::payments(score, profile, riichi::WinMethod::Ron,
                                              1, 0, 0, game.honba());
  RIICHI_REQUIRE(payment.valid);
  RIICHI_REQUIRE(game.apply_turn_action(0, declaration));
  RIICHI_REQUIRE_EQ(game.riichi_sticks(), 2);
  const std::array ron{Reaction{.player = 1, .kind = ReactionKind::Ron}};
  RIICHI_REQUIRE(game.resolve_reactions(ron));
  RIICHI_REQUIRE_EQ(game.result().reason, EndReason::Ron);
  RIICHI_REQUIRE_EQ(game.result().win_han[1], score.han);
  RIICHI_REQUIRE_EQ(game.result().win_yakuman[1], score.yakuman_multiplier);
  RIICHI_REQUIRE_EQ(game.result().win_han[0], 0);
  RIICHI_REQUIRE_EQ(game.result().point_deltas[0], payment.deltas[0]);
  RIICHI_REQUIRE_EQ(game.result().point_deltas[1], payment.deltas[1] + 1000);
  RIICHI_REQUIRE_EQ(game.riichi_sticks(), 0);
  RIICHI_REQUIRE(!game.player(0).riichi);
}

RIICHI_TEST(tsumo_result_exposes_only_the_winners_revealed_scoring) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  Game game{profile};
  game.reset_match(20261110);
  auto &state = const_cast<riichi::PlayerState &>(game.player(0));
  const auto drawn = state.concealed.back();
  state.concealed.clear();
  int groups = 0;
  for (const riichi::TileType tile : std::array<riichi::TileType,6>{0,9,18,27,31,32}) {
    if (tile == drawn.type || groups == 4) { continue; }
    for (int copy = 0; copy < 3; ++copy) {
      RIICHI_REQUIRE(state.concealed.push_back({.type=tile}));
    }
    ++groups;
  }
  RIICHI_REQUIRE(state.concealed.push_back({.type=drawn.type}));
  RIICHI_REQUIRE(state.concealed.push_back(drawn));
  RIICHI_REQUIRE(game.apply_turn_action(0,TurnAction{.kind=TurnActionKind::Tsumo,.tile=drawn}));
  RIICHI_REQUIRE_EQ(game.phase(),Phase::Finished);
  RIICHI_REQUIRE(game.result().win_han[0] > 0 || game.result().win_yakuman[0] > 0);
  for (std::size_t seat = 1; seat < 4; ++seat) {
    RIICHI_REQUIRE_EQ(game.result().win_han[seat],0);
    RIICHI_REQUIRE_EQ(game.result().win_yakuman[seat],0);
  }
}

RIICHI_TEST(middle_tile_chi_does_not_forbid_unrelated_sequence_ends) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  bool exercised = false;
  const auto middle = riichi::make_tile(riichi::Suit::Pin, 5);
  const auto start = riichi::make_tile(riichi::Suit::Pin, 4);
  for (std::uint64_t seed = 0; seed < 512 && !exercised; ++seed) {
    Game game{profile};
    game.reset_match(seed);
    const auto actions = game.legal_turn_actions();
    const auto discard = std::find_if(actions.begin(), actions.end(), [](const TurnAction &action) {
      return action.kind == TurnActionKind::Discard && action.tile.type == middle;
    });
    if (discard == actions.end()) continue;
    RIICHI_REQUIRE(game.apply_turn_action(0, *discard));
    const auto reactions = game.legal_reactions(1);
    const auto chi = std::find_if(reactions.begin(), reactions.end(), [](const Reaction &reaction) {
      return reaction.kind == ReactionKind::Chi && reaction.chi_start == start;
    });
    if (chi == reactions.end()) continue;
    RIICHI_REQUIRE(game.resolve_reactions(std::span<const Reaction>{&*chi, 1}));
    RIICHI_REQUIRE(game.is_kuikae_discard_forbidden(middle));
    RIICHI_REQUIRE(!game.is_kuikae_discard_forbidden(riichi::make_tile(riichi::Suit::Pin, 3)));
    RIICHI_REQUIRE(!game.is_kuikae_discard_forbidden(riichi::make_tile(riichi::Suit::Pin, 7)));
    exercised = true;
  }
  RIICHI_REQUIRE(exercised);
}

RIICHI_TEST(round_wind_tracks_the_initial_dealer) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  profile.nagashi_mangan = false;
  Game game{profile};
  game.reset_match(7788, 2);
  for (std::uint8_t hand = 0; hand < 4; ++hand) {
    for (std::uint16_t step = 0; step < 256 && game.phase() != Phase::Finished; ++step) {
      if (game.phase() == Phase::Discard) {
        const auto actions = game.legal_turn_actions();
        const auto *discard = first_discard(actions);
        RIICHI_REQUIRE(discard != nullptr);
        RIICHI_REQUIRE(game.apply_turn_action(game.current_player(), *discard));
      } else {
        RIICHI_REQUIRE(game.resolve_reactions({}));
      }
    }
    RIICHI_REQUIRE_EQ(game.phase(), Phase::Finished);
    RIICHI_REQUIRE(!game.result().dealer_continues);
    RIICHI_REQUIRE(game.start_next_hand(7789 + hand));
    RIICHI_REQUIRE_EQ(game.round_wind(), hand == 3 ? riichi::kSouth : riichi::kEast);
    RIICHI_REQUIRE_EQ(game.dealer(), (hand + 3) % 4);
  }
}

RIICHI_TEST(chi_is_illegal_when_every_remaining_tile_is_kuikae_forbidden) {
  for (const bool prohibit : {false,true}) {
    for (const bool upper_end : {false,true}) {
      for (const bool escape_tile : {false,true}) {
        auto profile = RuleProfile::mahjong_soul_four_player();
        profile.prohibit_kuikae = prohibit;
        Game game{profile};
        game.reset_match(20261110);
        const auto called = static_cast<riichi::TileType>(upper_end ? 21 : 18);
        const auto chi_start = static_cast<riichi::TileType>(upper_end ? 19 : 18);
        auto& source = const_cast<riichi::PlayerState&>(game.player(0));
        source.concealed.clear();
        for (riichi::TileType tile = 0; tile < 13; ++tile) {
          RIICHI_REQUIRE(source.concealed.push_back({.type=tile}));
        }
        RIICHI_REQUIRE(source.concealed.push_back({.type=called}));
        auto& caller = const_cast<riichi::PlayerState&>(game.player(1));
        caller.concealed.clear();
        caller.melds.clear();
        for (const riichi::TileType tile : std::array<riichi::TileType,3>{9,12,27}) {
          RIICHI_REQUIRE(caller.melds.push_back({.kind=riichi::MeldKind::Triplet,.tile=tile,.open=true}));
        }
        const std::array<riichi::TileType,4> hand{18,19,20,21};
        auto remaining_hand = hand;
        if (escape_tile) { remaining_hand[upper_end ? 0 : 3] = 22; }
        for (const auto tile : remaining_hand) { RIICHI_REQUIRE(caller.concealed.push_back({.type=tile})); }
        RIICHI_REQUIRE(game.apply_turn_action(0,{.kind=TurnActionKind::Discard,.tile={.type=called}}));
        const auto legal = game.legal_reactions(1);
        const auto chi = std::find_if(legal.begin(),legal.end(),[chi_start](const Reaction& r) {
          return r.kind == ReactionKind::Chi && r.chi_start == chi_start;
        });
        const bool should_allow = !prohibit || escape_tile;
        RIICHI_REQUIRE_EQ(chi != legal.end(),should_allow);
        if (should_allow) {
          const auto selected = *chi;
          RIICHI_REQUIRE(game.resolve_reactions(std::span<const Reaction>{&selected,1}));
          RIICHI_REQUIRE(!game.legal_turn_actions().empty());
        } else {
          const Reaction rejected{.player=1,.kind=ReactionKind::Chi,.chi_start=chi_start};
          RIICHI_REQUIRE(!game.resolve_reactions(std::span<const Reaction>{&rejected,1}));
          RIICHI_REQUIRE(game.resolve_reactions({}));
        }
      }
    }
  }
}

RIICHI_TEST(fast_discard_and_riichi_gates_preserve_exact_legal_sets) {
    // Compare every physical discard (including missing reds) with enumeration
    // and compute riichi independently using the original wait-set definition.
    for (auto profile : {RuleProfile::mahjong_soul_four_player(),RuleProfile::mahjong_soul_three_player()}) {
        for (std::uint64_t seed=0;seed<60;++seed) {
            Game game(profile);
            game.reset_match(seed);
            for(int j=0;j<40 && game.phase()!=Phase::Finished;++j) {
                if(game.phase()==Phase::Reaction) {
                    auto s=static_cast<std::uint8_t>((game.current_player()+1)%profile.player_count);
                    const std::array bad{Reaction{s,ReactionKind::Pass,0}};
                    RIICHI_REQUIRE(!game.resolve_reactions(bad));
                    RIICHI_REQUIRE(game.resolve_reactions({}));
                    continue;
                }
                const auto seat=game.current_player();
                const auto& state=game.player(seat);
                const auto actions=game.legal_turn_actions();
                auto contains=[&](auto a){return std::find(actions.begin(),actions.end(),a)!=actions.end();};
                for (riichi::TileType t=0;t<34;++t) {
                    for(bool red:{false,true}) {
                        TurnAction discard{TurnActionKind::Discard,riichi::Tile{t,red}};
                        auto copy=game;
                        RIICHI_REQUIRE_EQ(copy.apply_turn_action(seat,discard),contains(discard));
                        if (!contains(discard)) continue;
                        auto counts=riichi::tile_counts(state.concealed.span());
                        --counts[t];
                        const bool ready=!state.riichi && state.points>=1000 &&
                           game.wall().live_tiles_remaining()>=profile.min_live_tiles_for_riichi &&
                           riichi::hand_is_closed(state.melds.span()) &&
                           riichi::HandAnalyzer::winning_tiles(counts,state.melds.span(),profile).any();
                        RIICHI_REQUIRE_EQ(ready,contains(TurnAction{TurnActionKind::RiichiDiscard,discard.tile}));
                    }
                }
                const auto* choice=first_discard(actions);
                RIICHI_REQUIRE(choice && game.apply_turn_action(seat,*choice));
            }
        }
    }
}
