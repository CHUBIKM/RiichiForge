#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

// Keep deep rule calls out of each GPU caller's register/stack frame.
#ifdef __CUDACC_RTC__
#define RIICHI_DEVICE_CALL __noinline__
#else
#define RIICHI_DEVICE_CALL
#endif

namespace riichi {

using TileType = std::uint8_t;

inline constexpr TileType kTileTypeCount = 34;
inline constexpr TileType kInvalidTile = 0xFF;

inline constexpr TileType kEast = 27;
inline constexpr TileType kSouth = 28;
inline constexpr TileType kWest = 29;
inline constexpr TileType kNorth = 30;
inline constexpr TileType kWhite = 31;
inline constexpr TileType kGreen = 32;
inline constexpr TileType kRed = 33;

enum class Suit : std::uint8_t {
    Man,
    Pin,
    Sou,
    Honor,
    Invalid,
};

struct Tile {
    TileType type = kInvalidTile;
    bool red = false;

    [[nodiscard]] constexpr bool valid() const noexcept { return type < kTileTypeCount; }
    [[nodiscard]] constexpr bool operator==(const Tile&) const noexcept = default;
};

using TileCounts = std::array<std::uint8_t, kTileTypeCount>;

[[nodiscard]] constexpr bool is_valid_tile_type(TileType type) noexcept {
    return type < kTileTypeCount;
}

[[nodiscard]] constexpr Suit suit_of(TileType type) noexcept {
    if (type < 9) {
        return Suit::Man;
    }
    if (type < 18) {
        return Suit::Pin;
    }
    if (type < 27) {
        return Suit::Sou;
    }
    if (type < kTileTypeCount) {
        return Suit::Honor;
    }
    return Suit::Invalid;
}

[[nodiscard]] constexpr bool is_suited(TileType type) noexcept {
    return type < 27;
}

[[nodiscard]] constexpr bool is_honor(TileType type) noexcept {
    return type >= 27 && type < kTileTypeCount;
}

[[nodiscard]] constexpr std::uint8_t rank_of(TileType type) noexcept {
    return is_suited(type) ? static_cast<std::uint8_t>((type % 9) + 1) : 0;
}

[[nodiscard]] constexpr TileType make_tile(Suit suit, std::uint8_t rank) noexcept {
    if (rank == 0 || rank > 9) {
        return kInvalidTile;
    }
    switch (suit) {
        case Suit::Man:
            return static_cast<TileType>(rank - 1);
        case Suit::Pin:
            return static_cast<TileType>(9 + rank - 1);
        case Suit::Sou:
            return static_cast<TileType>(18 + rank - 1);
        default:
            return kInvalidTile;
    }
}

[[nodiscard]] constexpr bool is_terminal(TileType type) noexcept {
    if (!is_suited(type)) {
        return false;
    }
    const auto rank = rank_of(type);
    return rank == 1 || rank == 9;
}

[[nodiscard]] constexpr bool is_terminal_or_honor(TileType type) noexcept {
    return is_terminal(type) || is_honor(type);
}

[[nodiscard]] constexpr bool is_simple(TileType type) noexcept {
    return is_suited(type) && !is_terminal(type);
}

[[nodiscard]] constexpr bool is_wind(TileType type) noexcept {
    return type >= kEast && type <= kNorth;
}

[[nodiscard]] constexpr bool is_dragon(TileType type) noexcept {
    return type >= kWhite && type <= kRed;
}

[[nodiscard]] constexpr bool same_suit(TileType left, TileType right) noexcept {
    return suit_of(left) == suit_of(right) && is_suited(left) && is_suited(right);
}

#ifndef __CUDACC_RTC__
[[nodiscard]] std::string_view tile_name(TileType type) noexcept;
[[nodiscard]] std::string tile_name(Tile tile);
#endif

[[nodiscard]] std::uint16_t count_tiles(const TileCounts& counts) noexcept;

}  // namespace riichi
