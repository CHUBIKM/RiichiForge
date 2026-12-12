#pragma once

#include <bitset>
#include <cstdint>
#include <span>

#include "riichi/fixed_vector.hpp"
#include "riichi/rules.hpp"

namespace riichi {

enum class MeldKind : std::uint8_t {
    Sequence,
    Triplet,
    Quad,
};

struct Meld {
    MeldKind kind = MeldKind::Sequence;
    TileType tile = kInvalidTile;  // Sequence start, or triplet/quad tile type.
    bool open = false;
    std::uint8_t red_count = 0;

    [[nodiscard]] constexpr bool operator==(const Meld&) const noexcept = default;
};

using MeldList = FixedVector<Meld, 4>;

enum class HandShape : std::uint8_t {
    Standard,
    SevenPairs,
    ThirteenOrphans,
};

enum class WaitShape : std::uint8_t {
    Ryanmen,
    Kanchan,
    Penchan,
    Tanki,
    Shanpon,
};

struct Group {
    MeldKind kind = MeldKind::Sequence;
    TileType tile = kInvalidTile;
    bool open = false;
};

struct Decomposition {
    HandShape shape = HandShape::Standard;
    std::array<Group, 4> groups{};
    std::uint8_t group_count = 0;
    TileType pair = kInvalidTile;
};

using DecompositionList = FixedVector<Decomposition, 128>;

struct WinPlacement {
    WaitShape wait = WaitShape::Ryanmen;
    std::uint8_t group_index = 0xFF;  // 0-3: group, 4: pair.
};

using WinPlacementList = FixedVector<WinPlacement, 5>;
using WaitSet = std::bitset<kTileTypeCount>;

struct DiscardAnalysis {
    // 99 for absent/invalid discard; otherwise structural shanten, 0..8.
    std::array<int, kTileTypeCount> shanten{};
    std::array<std::uint16_t, kTileTypeCount> ukeire{};
    // Types with at least one unseen copy that strictly lower shanten.
    std::array<WaitSet, kTileTypeCount> improving{};
};

[[nodiscard]] TileCounts tile_counts(std::span<const Tile> tiles) noexcept;
[[nodiscard]] std::uint8_t logical_meld_tile_count(const Meld& meld) noexcept;
[[nodiscard]] bool meld_is_valid(const Meld& meld, const RuleProfile& profile) noexcept;
[[nodiscard]] bool hand_is_closed(std::span<const Meld> melds) noexcept;
[[nodiscard]] std::uint16_t combined_count_for_type(
    TileType type, const TileCounts& concealed, std::span<const Meld> melds) noexcept;

class HandAnalyzer {
public:
    // -1: complete, 0: tenpai, 1..8: tiles away; 99: invalid inventory/size.
    // Includes standard, seven-pairs and thirteen-orphans shapes.
    [[nodiscard]] static int shanten(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    // Slow independent full-hand DFS retained for regression/differential tests.
    [[nodiscard]] static int shanten_reference(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    // Analyze every present discard in one validated 14-logical-tile hand.
    // visible includes own hand/melds and the discarded tile remains visible.
    [[nodiscard]] static DiscardAnalysis analyze_discards(
        const TileCounts& concealed, std::span<const Meld> melds,
        const TileCounts& visible, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_agari(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_tenpai(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static WaitSet winning_tiles(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_kokushi(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_chiitoitsu(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static DecompositionList enumerate(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static WinPlacementList winning_tile_placements(
        const Decomposition& decomposition, TileType winning_tile) noexcept;

#ifdef __CUDACC_RTC__
    // NVRTC builds one translation unit. Stream decompositions directly to
    // the scorer to avoid materializing 128 structs per CUDA thread.
    template <typename Emit>
    static void visit(const TileCounts& concealed, std::span<const Meld> melds,
                      const RuleProfile& profile, Emit& emit) noexcept;
#endif

private:
    [[nodiscard]] static bool has_valid_inventory(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    // Internal entry points require a previously checked physical inventory.
    [[nodiscard]] static bool is_agari_with_valid_inventory(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_kokushi_with_valid_inventory(
        const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept;
    [[nodiscard]] static bool is_chiitoitsu_with_valid_inventory(
        const TileCounts& concealed, std::span<const Meld> melds) noexcept;
    [[nodiscard]] static bool is_standard_agari(
        TileCounts concealed, std::uint8_t fixed_melds, const RuleProfile& profile) noexcept;
};

}  // namespace riichi
