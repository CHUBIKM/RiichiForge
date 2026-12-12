#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "riichi/rules.hpp"

namespace riichi {

class Wall {
public:
    static constexpr std::uint8_t kMaxTiles = 136;

    // An invalid profile leaves an empty wall with no available draws.
    void reset(const RuleProfile& profile, std::uint64_t seed) noexcept;

    [[nodiscard]] std::optional<Tile> draw_live() noexcept;
    [[nodiscard]] std::optional<Tile> draw_replacement() noexcept;
    [[nodiscard]] bool reveal_next_dora() noexcept;

    [[nodiscard]] const RuleProfile& profile() const noexcept { return profile_; }
    [[nodiscard]] std::uint8_t tile_count() const noexcept { return tile_count_; }
    [[nodiscard]] std::uint8_t live_tiles_remaining() const noexcept {
        return static_cast<std::uint8_t>(live_end_ - live_front_);
    }
    [[nodiscard]] std::uint8_t replacement_draws_used() const noexcept { return replacement_draws_used_; }
    [[nodiscard]] std::uint8_t visible_dora_count() const noexcept { return visible_dora_count_; }
    [[nodiscard]] bool can_draw_replacement() const noexcept;
    [[nodiscard]] Tile dora_indicator(std::uint8_t index) const noexcept;
    [[nodiscard]] Tile ura_dora_indicator(std::uint8_t index) const noexcept;
    // Privileged histogram for training only; never included in public observations.
    [[nodiscard]] TileCounts training_live_counts() const noexcept;

private:
#if defined(__CUDACC_RTC__) || defined(RIICHI_BENCHMARK_REPLAY)
  friend struct WallReplay;
#endif
    [[nodiscard]] static std::uint64_t next_random(std::uint64_t& state) noexcept;
    void shuffle(std::uint64_t seed) noexcept;
    void move_live_tail_into_dead_wall() noexcept;

    RuleProfile profile_{};
    std::array<Tile, kMaxTiles> tiles_{};
    std::array<Tile, 4> extended_rinshan_{};
    std::uint8_t tile_count_ = 0;
    std::uint8_t dead_start_ = 0;
    std::uint8_t live_front_ = 0;
    std::uint8_t live_end_ = 0;
    std::uint8_t replacement_draws_used_ = 0;
    std::uint8_t extended_rinshan_count_ = 0;
    std::uint8_t visible_dora_count_ = 0;
};

}  // namespace riichi
