#include "riichi/tile.hpp"

namespace riichi {

#ifndef __CUDACC_RTC__
std::string_view tile_name(TileType type) noexcept {
    static constexpr std::array<std::string_view, kTileTypeCount> kNames = {
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
        "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
        "E", "S", "W", "N", "P", "F", "C",
    };
    return type < kTileTypeCount ? kNames[type] : "?";
}

std::string tile_name(Tile tile) {
    if (!tile.valid()) {
        return "?";
    }
    std::string name{tile_name(tile.type)};
    if (tile.red) {
        name.insert(name.begin(), '0');
        name.erase(name.begin() + 1);
    }
    return name;
}

#endif
std::uint16_t count_tiles(const TileCounts& counts) noexcept {
    std::uint16_t total = 0;
    for (const auto count : counts) {
        total = static_cast<std::uint16_t>(total + count);
    }
    return total;
}

}  // namespace riichi
