#include "riichi/wall.hpp"

#include <utility>

namespace riichi {

namespace {

constexpr std::uint8_t kDoraSlots = 5;
constexpr std::uint8_t kIndicatorTiles = kDoraSlots * 2;
constexpr std::uint8_t kStandardRinshanTiles = 4;

}  // namespace

void Wall::reset(const RuleProfile& profile, std::uint64_t seed) noexcept {
    profile_ = profile;
    tile_count_ = 0;
    dead_start_ = 0;
    live_front_ = 0;
    live_end_ = 0;
    replacement_draws_used_ = 0;
    extended_rinshan_count_ = 0;
    visible_dora_count_ = 0;
    if (!profile_.is_valid()) {
        return;
    }

    for (TileType type = 0; type < kTileTypeCount; ++type) {
        const auto copies = profile_.copies[type];
        const auto red_copies = profile_.red_copies[type];
        for (std::uint8_t copy = 0; copy < copies; ++copy) {
            tiles_[tile_count_++] = Tile{.type = type, .red = copy < red_copies};
        }
    }

    shuffle(seed);
    dead_start_ = static_cast<std::uint8_t>(tile_count_ - profile_.dead_wall_tiles);
    live_front_ = 0;
    live_end_ = dead_start_;
    replacement_draws_used_ = 0;
    extended_rinshan_count_ = 0;
    visible_dora_count_ = 1;
}

std::optional<Tile> Wall::draw_live() noexcept {
    if (live_front_ >= live_end_) {
        return std::nullopt;
    }
    return tiles_[live_front_++];
}

bool Wall::can_draw_replacement() const noexcept {
    if (replacement_draws_used_ >= profile_.rinshan_limit || live_front_ >= live_end_) {
        return false;
    }
    if (replacement_draws_used_ < kStandardRinshanTiles) {
        return true;
    }
    return static_cast<std::uint8_t>(replacement_draws_used_ - kStandardRinshanTiles) <
           extended_rinshan_count_;
}

std::optional<Tile> Wall::draw_replacement() noexcept {
    if (!can_draw_replacement()) {
        return std::nullopt;
    }

    Tile drawn{};
    if (replacement_draws_used_ < kStandardRinshanTiles) {
        drawn = tiles_[static_cast<std::uint8_t>(dead_start_ + kIndicatorTiles + replacement_draws_used_)];
    } else {
        drawn = extended_rinshan_[replacement_draws_used_ - kStandardRinshanTiles];
    }

    ++replacement_draws_used_;
    move_live_tail_into_dead_wall();
    return drawn;
}

bool Wall::reveal_next_dora() noexcept {
    if (tile_count_ == 0 || visible_dora_count_ >= profile_.max_dora_indicators) {
        return false;
    }
    ++visible_dora_count_;
    return true;
}

Tile Wall::dora_indicator(std::uint8_t index) const noexcept {
    if (index >= visible_dora_count_ || index >= kDoraSlots) {
        return {};
    }
    return tiles_[static_cast<std::uint8_t>(dead_start_ + index * 2)];
}

Tile Wall::ura_dora_indicator(std::uint8_t index) const noexcept {
    if (tile_count_ == 0 || index >= profile_.max_dora_indicators || index >= kDoraSlots) {
        return {};
    }
    return tiles_[static_cast<std::uint8_t>(dead_start_ + index * 2 + 1)];
}

TileCounts Wall::training_live_counts() const noexcept {
    TileCounts counts{};
    for (auto i = live_front_; i < live_end_; ++i) { ++counts[tiles_[i].type]; }
    return counts;
}

std::uint64_t Wall::next_random(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    auto value = state;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

void Wall::shuffle(std::uint64_t seed) noexcept {
    for (std::uint8_t index = static_cast<std::uint8_t>(tile_count_ - 1); index > 0; --index) {
        const auto random = next_random(seed);
        const auto other = static_cast<std::uint8_t>(random % static_cast<std::uint64_t>(index + 1));
        std::swap(tiles_[index], tiles_[other]);
    }
}

void Wall::move_live_tail_into_dead_wall() noexcept {
    const auto tail = tiles_[--live_end_];
    if (extended_rinshan_count_ < extended_rinshan_.size()) {
        extended_rinshan_[extended_rinshan_count_++] = tail;
    }
}

}  // namespace riichi
