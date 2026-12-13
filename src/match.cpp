#include "riichi/match.hpp"

#include <algorithm>

namespace riichi {

namespace {

[[nodiscard]] TileType wind_for_round(std::uint8_t round_index) noexcept {
  constexpr std::array<TileType, 4> kWinds = {kEast, kSouth, kWest, kNorth};
  return kWinds[round_index % kWinds.size()];
}

[[nodiscard]] std::array<std::uint8_t, 4>
ranked_players(const RuleProfile &profile,
               const std::array<std::int32_t, 4> &points,
               std::uint8_t dealer) noexcept {
  std::array<std::uint8_t, 4> ranked{0, 1, 2, 3};
  const auto player_count = profile.player_count;
  std::sort(
      ranked.begin(), ranked.begin() + player_count,
      [&points, dealer, player_count](std::uint8_t left, std::uint8_t right) {
        if (points[left] != points[right]) {
          return points[left] > points[right];
        }
        const auto left_seat = static_cast<std::uint8_t>(
            (left + player_count - dealer) % player_count);
        const auto right_seat = static_cast<std::uint8_t>(
            (right + player_count - dealer) % player_count);
        return left_seat < right_seat;
      });
  return ranked;
}

[[nodiscard]] bool dealer_won(const HandResult &result,
                              std::uint8_t dealer) noexcept {
  return std::find(result.winners.begin(), result.winners.end(), dealer) !=
         result.winners.end();
}

} // namespace

Match::Match(RuleProfile profile) noexcept
    : profile_(profile), game_(profile), finished_(!profile.is_valid()) {}

RIICHI_DEVICE_CALL void Match::reset(std::uint64_t seed, std::uint8_t dealer) noexcept {
  round_index_ = 0;
  hand_index_ = 0;
  finished_ = !profile_.is_valid();
  settlement_ = MatchSettlement{};
  game_.reset_match(seed, dealer, current_round_wind());
  initial_dealer_ = game_.dealer();
}

RIICHI_DEVICE_CALL bool Match::advance(std::uint64_t seed) noexcept {
  if (!profile_.is_valid() || finished_ || game_.phase() != Phase::Finished) {
    return false;
  }
  if (profile_.match.length == MatchLength::SingleHand || should_finish_after_hand()) {
    finalize();
    return true;
  }

  auto next_dealer = game_.dealer();
  if (!game_.result().dealer_continues) {
    next_dealer =
        static_cast<std::uint8_t>((next_dealer + 1) % profile_.player_count);
    ++hand_index_;
    if (hand_index_ == profile_.player_count) {
      hand_index_ = 0;
      ++round_index_;
    }
  }

  if (!game_.start_next_hand(seed, next_dealer, current_round_wind())) {
    finalize();
  }
  return true;
}

MatchSettlement Match::settle(const RuleProfile &profile,
                              const std::array<std::int32_t, 4> &points,
                              std::uint8_t dealer) noexcept {
  MatchSettlement result{};
  if (profile.player_count < 3 || profile.player_count > 4 ||
      dealer >= profile.player_count) {
    return result;
  }

  result.valid = true;
  // For MahJax the 30,000-point target only controls the match end.
  // Default order_points are zero, with no oka or separate return deduction.
  const auto basis = profile.mahjax ? profile.starting_points : profile.return_points;
  result.oka = static_cast<std::int32_t>(profile.player_count) *
               (basis - profile.starting_points);
  result.raw_points = points;
  const auto ranked = ranked_players(profile, points, dealer);
  for (std::uint8_t placement = 0; placement < profile.player_count;
       ++placement) {
    const auto player = ranked[placement];
    result.placements[player] = placement;
    auto score = (points[player] - basis) / 100;
    score += static_cast<std::int32_t>(profile.match.uma[placement]) * 10;
    if (placement == 0) {
      score += result.oka / 100;
    }
    result.score_tenths[player] = score;
  }
  return result;
}

bool Match::should_finish_after_hand() const noexcept {
  std::array<std::int32_t, 4> points{};
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    points[player] = game_.player(player).points;
    if (profile_.immediate_tobi && points[player] < 0) {
      return true;
    }
  }

  const auto ranked = ranked_players(profile_, points, initial_dealer_);
  const auto leader = ranked[0];
  const bool target_reached = points[leader] >= profile_.return_points;
  const auto scheduled_rounds = profile_.match.scheduled_rounds();
  const bool all_last = hand_index_ + 1 == profile_.player_count;
  const bool dealer_keeps = game_.result().dealer_continues;
  if (profile_.mahjax) {
    if (game_.result().reason >= EndReason::NineTerminals) return false;
    const int round = round_index_ * 4 + hand_index_;
    const int last = scheduled_rounds * 4 - 1;
    return (round >= last + 4 && !dealer_keeps) ||
           (round >= last && target_reached && (!dealer_keeps || leader == game_.dealer()));
  }
  const bool double_ron_dealer_priority =
      profile_.match.dealer_renchan_priority_on_double_ron && dealer_keeps &&
      game_.result().reason == EndReason::Ron &&
      game_.result().winners.size() > 1;

  if (round_index_ + 1 < scheduled_rounds) {
    return false;
  }
  if (round_index_ + 1 == scheduled_rounds) {
    if (!all_last) {
      return false;
    }
    if (!dealer_keeps) {
      return target_reached || !profile_.match.allow_extra_round;
    }
    if (double_ron_dealer_priority) {
      return false;
    }
    const bool dealer_is_leader = leader == game_.dealer();
    const bool can_agariyame = profile_.match.automatic_agariyame &&
                               dealer_won(game_.result(), game_.dealer());
    const bool can_tenpaiyame =
        profile_.match.automatic_tenpaiyame &&
        game_.result().reason == EndReason::ExhaustiveDraw;
    return target_reached && dealer_is_leader &&
           (can_agariyame || can_tenpaiyame);
  }

  if (round_index_ == scheduled_rounds) {
    if (target_reached && !double_ron_dealer_priority) {
      return true;
    }
    return all_last && !dealer_keeps;
  }

  return true;
}

void Match::finalize() noexcept {
  std::array<std::int32_t, 4> before_riichi_payout{};
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    before_riichi_payout[player] = game_.player(player).points;
  }
  const auto ranked =
      ranked_players(profile_, before_riichi_payout, initial_dealer_);
  game_.award_remaining_riichi_sticks(ranked[0]);

  std::array<std::int32_t, 4> final_points{};
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    final_points[player] = game_.player(player).points;
  }
  settlement_ = settle(profile_, final_points, initial_dealer_);
  finished_ = true;
}

TileType Match::current_round_wind() const noexcept {
  return wind_for_round(round_index_);
}

} // namespace riichi
