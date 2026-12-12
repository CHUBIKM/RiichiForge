#pragma once

#include <array>
#include <cstdint>

#include "riichi/game.hpp"

namespace riichi {

struct MatchSettlement {
  bool valid = false;
  std::int32_t oka = 0;
  std::array<std::int32_t, 4> raw_points{};
  std::array<std::uint8_t, 4> placements{kNoPlayer, kNoPlayer, kNoPlayer,
                                         kNoPlayer};
  // Final scores in tenths of a thousand points. For example, 123 represents
  // +12.3.
  std::array<std::int32_t, 4> score_tenths{};
};

class Match {
public:
  explicit Match(RuleProfile profile) noexcept;

  void reset(std::uint64_t seed, std::uint8_t dealer = 0) noexcept;
  [[nodiscard]] bool advance(std::uint64_t seed) noexcept;

  [[nodiscard]] Game &game() noexcept { return game_; }
  [[nodiscard]] const Game &game() const noexcept { return game_; }
  [[nodiscard]] bool finished() const noexcept { return finished_; }
  [[nodiscard]] std::uint8_t round_index() const noexcept {
    return round_index_;
  }
  [[nodiscard]] std::uint8_t hand_index() const noexcept { return hand_index_; }
  [[nodiscard]] const MatchSettlement &settlement() const noexcept {
    return settlement_;
  }

  [[nodiscard]] static MatchSettlement
  settle(const RuleProfile &profile, const std::array<std::int32_t, 4> &points,
         std::uint8_t dealer) noexcept;

private:
  [[nodiscard]] bool should_finish_after_hand() const noexcept;
  void finalize() noexcept;
  [[nodiscard]] TileType current_round_wind() const noexcept;

  RuleProfile profile_{};
  Game game_;
  std::uint8_t round_index_ = 0;
  std::uint8_t hand_index_ = 0;
  std::uint8_t initial_dealer_ = 0;
  bool finished_ = false;
  MatchSettlement settlement_{};
};

} // namespace riichi
