#include "riichi/hand.hpp"
#include "riichi/discard_tables.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace riichi {

namespace {

#ifdef __CUDACC_RTC__
__constant__
#endif
constexpr std::array<TileType, 13> kKokushiTiles = {
    make_tile(Suit::Man, 1), make_tile(Suit::Man, 9), make_tile(Suit::Pin, 1),
    make_tile(Suit::Pin, 9), make_tile(Suit::Sou, 1), make_tile(Suit::Sou, 9),
    kEast, kSouth, kWest, kNorth, kWhite, kGreen, kRed,
};

#ifdef __CUDACC_RTC__
#include "device/hand.cuh"
#else
// A suit decomposition is a bitset of (head, melds, partials). For a fixed
// number of melds and head, more partials dominates fewer partials. The table
// retains all attainable states; global DP caps useful partials at 4-melds.
constexpr std::uint64_t suit_state_mask(int max_groups, int max_partials) noexcept {
    std::uint64_t mask = 0;
    for (int head = 0; head < 2; ++head) {
        for (int groups = 0; groups <= max_groups; ++groups) {
            for (int partials = 0; partials <= max_partials; ++partials) {
                mask |= std::uint64_t{1} << (head * 25 + groups * 5 + partials);
            }
        }
    }
    return mask;
}

constexpr std::array<std::uint32_t,9> kPowers5{1,5,25,125,625,3125,15625,78125,390625};
constexpr auto kCanAddGroup = suit_state_mask(3,4);
constexpr auto kCanAddPartial = suit_state_mask(4,3);
constexpr std::uint64_t kNoHead = (std::uint64_t{1} << 25) - 1;

struct SuitCacheEntry {
    std::uint64_t states = 0;
    std::uint32_t key = 0;
};
// Bounded, allocation-free hot path; per thread to avoid locks/data races.
// Collisions evict entries and never change the result. Rules are part of key.
thread_local std::array<SuitCacheEntry,32768> suit_cache{};

std::uint64_t suit_states(std::uint32_t code, std::uint8_t sequences) noexcept {
    if (code == 0) { return 1; }
    const auto key = code | (static_cast<std::uint32_t>(sequences) << 21);
    const auto slot = (key * std::uint32_t{2654435761}) >> 17;
    if (suit_cache[slot].states && suit_cache[slot].key == key) {
        return suit_cache[slot].states;
    }
    std::array<std::uint8_t,9> counts{};
    auto digits = code;
    int first = 0;
    for (int i = 0; i < 9; ++i) {
        counts[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(digits % 5);
        digits /= 5;
    }
    while (!counts[static_cast<std::size_t>(first)]) { ++first; }
    const auto index = static_cast<std::size_t>(first);
    const auto unit = kPowers5[index];
    auto states = suit_states(code - unit, sequences); // leave one isolated
    const auto add_group = [](std::uint64_t child) { return (child & kCanAddGroup) << 5; };
    const auto add_partial = [](std::uint64_t child) { return (child & kCanAddPartial) << 1; };
    if (counts[index] >= 3) {
        states |= add_group(suit_states(code - 3 * unit, sequences));
    }
    if (counts[index] >= 2) {
        const auto child = suit_states(code - 2 * unit, sequences);
        states |= add_partial(child);
        states |= (child & kNoHead) << 25;
    }
    const auto sequence_allowed = [sequences](int start) {
        return start >= 0 && start <= 6 && (sequences & (1 << start));
    };
    if (sequence_allowed(first) && counts[index+1] && counts[index+2]) {
        states |= add_group(suit_states(code-unit-kPowers5[index+1]-kPowers5[index+2], sequences));
    }
    for (int gap = 1; gap <= 2; ++gap) {
        const auto other = static_cast<std::size_t>(first + gap);
        if (other < 9 && counts[other] &&
            (sequence_allowed(first) || (gap == 1 && sequence_allowed(first-1)))) {
            states |= add_partial(suit_states(code-unit-kPowers5[other], sequences));
        }
    }
    // Recursion may have evicted this slot, so write it only after all children.
    suit_cache[slot] = SuitCacheEntry{states, key};
    return states;
}

struct ShantenRules {
    std::array<std::uint8_t,4> sequences{};
    bool kokushi_enabled = true;
    explicit ShantenRules(const RuleProfile& profile) noexcept {
        for (std::size_t suit = 0; suit < 3; ++suit) {
            for (std::size_t start = 0; start < 7; ++start) {
                if (profile.sequence_allowed(static_cast<TileType>(suit*9+start))) {
                    sequences[suit] |= static_cast<std::uint8_t>(1 << start);
                }
            }
        }
        for (const auto tile : kKokushiTiles) { kokushi_enabled &= profile.tile_enabled(tile); }
    }
};

// Bit i = head*25 + groups*5 + partials. A decomposition with p partials
// also admits every smaller p, so dropping sums with g+p>4 loses no optimum.
// The merge mask prevents carries across fields during a shift.
struct FrontierTables {
    std::array<std::uint64_t, 50> join{};
    std::array<std::uint64_t, 9> better{};
    constexpr FrontierTables() {
        for (std::size_t i = 0; i < 50; ++i) {
            const auto h = i / 25, g = i / 5 % 5, p = i % 5;
            if (g + p > 4) { continue; }
            for (std::size_t j = 0; j < 50; ++j) {
                if (h + j / 25 <= 1 && g + p + j / 5 % 5 + j % 5 <= 4) {
                    join[i] |= std::uint64_t{1} << j;
                }
            }
            for (std::size_t s = 0; s <= 8; ++s) {
                if (s + h + 2*g + p > 8) { better[s] |= std::uint64_t{1} << i; }
            }
        }
    }
};
constexpr FrontierTables frontier{};

std::uint64_t combine(std::uint64_t a, std::uint64_t b) noexcept {
    if (a > b) { std::swap(a, b); }
    std::uint64_t result = 0;
    while (a) {
        const auto i = static_cast<std::size_t>(std::countr_zero(a));
        result |= (b & frontier.join[i]) << i;
        a &= a - 1;
    }
    return result;
}

// Given the other three suits and fixed melds, which states of the fourth
// would lower shanten? The same mask serves all nine draws in this suit.
std::uint64_t improvement_mask(std::uint64_t rest, int base) noexcept {
    std::uint64_t mask = 0;
    const auto target = frontier.better[static_cast<std::size_t>(base)];
    while (rest) {
        const auto i = static_cast<std::size_t>(std::countr_zero(rest));
        mask |= (target >> i) & frontier.join[i];
        rest &= rest - 1;
    }
    return mask;
}

void evaluate_discards(DiscardAnalysis& result, const TileCounts& counts, std::size_t fixed,
                       const TileCounts& visible, const RuleProfile& profile) noexcept {
    const ShantenRules rules{profile};
    std::array<std::uint32_t,4> codes{};
    std::array<std::uint64_t,4> suits{};
    std::array<std::uint64_t,34> draws{};
    int pairs = 0, unique = 0, terminals = 0, terminal_pairs = 0;
    for (TileType t = 0; t < 34; ++t) {
        codes[t/9] += counts[t] * kPowers5[t%9];
        pairs += counts[t] >= 2;
        unique += counts[t] > 0;
        if (is_terminal_or_honor(t)) {
            terminals += counts[t] > 0;
            terminal_pairs += counts[t] >= 2;
        }
    }
    for (std::size_t s = 0; s < 4; ++s) {
        suits[s] = suit_states(codes[s], rules.sequences[s]);
    }
    for (TileType t = 0; t < 34; ++t) {
        if (visible[t] < profile.copies[t]) {
            draws[t] = suit_states(codes[t/9] + kPowers5[t%9], rules.sequences[t/9]);
        }
    }
    for (TileType d = 0; d < 34; ++d) {
        if (!counts[d]) { continue; }
        const auto code = codes[d/9] - kPowers5[d%9];
        auto after = suits;
        after[d/9] = suit_states(code, rules.sequences[d/9]);
        const auto fixed_state = std::uint64_t{1} << (5 * fixed);
        const auto left = combine(after[0], after[1]);
        const auto right = combine(combine(after[2], after[3]), fixed_state);
        const auto all = combine(left, right);
        int base = 0;
        while (base < 8 && !(all & frontier.better[static_cast<std::size_t>(base+1)])) {
            ++base;
        }
        const int n_unique = unique - (counts[d] == 1);
        const int seven = 6 - pairs + (counts[d] == 2) + std::max(0, 7 - n_unique);
        const bool has_pair = terminal_pairs > (is_terminal_or_honor(d) && counts[d] == 2);
        const int kokushi = rules.kokushi_enabled
            ? 13 - terminals + (is_terminal_or_honor(d) && counts[d] == 1) - has_pair : 99;
        if (!fixed) { base = std::min({base, seven, kokushi}); }
        result.shanten[d] = base;
        const auto left_fixed = combine(left, fixed_state);
        const std::array rest{combine(right, after[1]), combine(right, after[0]),
                              combine(left_fixed, after[3]), combine(left_fixed, after[2])};
        for (std::size_t s = 0; s < 4; ++s) {
            const auto mask = improvement_mask(rest[s], base);
            for (std::size_t t = 9*s; t < std::min(9*s+9, std::size_t{34}); ++t) {
                if (!draws[t]) { continue; }
                const auto n = counts[t] - (t == d);
                const auto draw = s == static_cast<std::size_t>(d/9)
                    ? suit_states(code + kPowers5[t%9], rules.sequences[s]) : draws[t];
                if ((mask & draw) || (!fixed && (
                    (seven == base && (n == 1 || (n == 0 && n_unique < 7))) ||
                    (kokushi == base && is_terminal_or_honor(static_cast<TileType>(t)) &&
                     (n == 0 || !has_pair))))) {
                    result.improving[d].set(t);
                    result.ukeire[d] = static_cast<std::uint16_t>(
                        result.ukeire[d] + profile.copies[t] - visible[t]);
                }
            }
        }
    }
}

int fast_shanten(const TileCounts& counts, std::size_t fixed, const ShantenRules& rules) noexcept {
    std::array<int,10> dp{};
    dp.fill(-1);
    dp[fixed] = 0;
    for (std::size_t suit = 0; suit < 4; ++suit) {
        std::uint32_t code = 0;
        const auto size = suit == 3 ? 7U : 9U;
        for (std::size_t i = 0; i < size; ++i) { code += counts[suit*9+i] * kPowers5[i]; }
        const auto states = suit_states(code, rules.sequences[suit]);
        std::array<int,10> next{};
        next.fill(-1);
        for (int head = 0; head <= 1; ++head) {
            for (int groups = 0; groups <= 4; ++groups) {
                const auto attainable = (states >> (head*25+groups*5)) & 31;
                if (!attainable) { continue; }
                const int partials = 63 - std::countl_zero(attainable);
                for (int old_head = 0; old_head + head <= 1; ++old_head) {
                    for (int old_groups = 0; old_groups + groups <= 4; ++old_groups) {
                        const auto old = dp[static_cast<std::size_t>(old_head*5+old_groups)];
                        if (old < 0) { continue; }
                        auto& target = next[static_cast<std::size_t>((old_head+head)*5+old_groups+groups)];
                        target = std::max(target, std::min(4-old_groups-groups, old+partials));
                    }
                }
            }
        }
        dp = next;
    }
    int best = 8;
    for (int head = 0; head <= 1; ++head) {
        for (int groups = 0; groups <= 4; ++groups) {
            const auto partials = dp[static_cast<std::size_t>(head*5+groups)];
            if (partials >= 0) { best = std::min(best, 8-2*groups-partials-head); }
        }
    }
    if (fixed == 0) {
        int pairs = 0, unique = 0, terminals = 0;
        bool terminal_pair = false;
        for (TileType tile = 0; tile < 34; ++tile) {
            unique += counts[tile] > 0;
            pairs += counts[tile] >= 2;
            if (is_terminal_or_honor(tile)) {
                terminals += counts[tile] > 0;
                terminal_pair |= counts[tile] >= 2;
            }
        }
        best = std::min(best, 6-pairs+std::max(0,7-unique));
        if (rules.kokushi_enabled) { best = std::min(best,13-terminals-static_cast<int>(terminal_pair)); }
    }
    return best;
}

void shanten_dfs(TileCounts& counts, const RuleProfile& profile, TileType start,
                 int groups, int partials, int pair, int& best) noexcept {
    while (start < kTileTypeCount && counts[start] == 0) {
        ++start;
    }
    if (start == kTileTypeCount) {
        best = std::min(best, 8 - 2 * groups - std::min(partials, 4 - groups) - pair);
        return;
    }
    if (groups < 4 && counts[start] >= 3) {
        counts[start] -= 3;
        shanten_dfs(counts, profile, start, groups + 1, partials, pair, best);
        counts[start] += 3;
    }
    if (groups < 4 && profile.sequence_allowed(start) && counts[start + 1] && counts[start + 2]) {
        --counts[start]; --counts[start + 1]; --counts[start + 2];
        shanten_dfs(counts, profile, start, groups + 1, partials, pair, best);
        ++counts[start]; ++counts[start + 1]; ++counts[start + 2];
    }
    if (counts[start] >= 2) {
        counts[start] -= 2;
        if (!pair) {
            shanten_dfs(counts, profile, start, groups, partials, 1, best);
        }
        if (groups + partials < 4) {
            shanten_dfs(counts, profile, start, groups, partials + 1, pair, best);
        }
        counts[start] += 2;
    }
    if (is_suited(start) && groups + partials < 4) {
        for (TileType gap = 1; gap <= 2; ++gap) {
            const auto other = static_cast<TileType>(start + gap);
            if (same_suit(start, other) && counts[other] &&
                // A partial must belong to at least one permitted sequence.
                ((profile.sequence_allowed(start) && other <= start + 2) ||
                 (gap == 1 && rank_of(start) >= 2 &&
                  profile.sequence_allowed(static_cast<TileType>(start - 1))))) {
                --counts[start]; --counts[other];
                shanten_dfs(counts, profile, start, groups, partials + 1, pair, best);
                ++counts[start]; ++counts[other];
            }
        }
    }
    --counts[start];
    shanten_dfs(counts, profile, start, groups, partials, pair, best);
    ++counts[start];
}

[[nodiscard]] bool is_standard_agari_recursive(
    TileCounts& counts, std::uint8_t groups_left, bool pair_taken, const RuleProfile& profile) noexcept {
    TileType first = kInvalidTile;
    for (TileType type = 0; type < kTileTypeCount; ++type) {
        if (counts[type] != 0) {
            first = type;
            break;
        }
    }

    if (first == kInvalidTile) {
        return groups_left == 0 && pair_taken;
    }

    if (!pair_taken && counts[first] >= 2) {
        counts[first] = static_cast<std::uint8_t>(counts[first] - 2);
        if (is_standard_agari_recursive(counts, groups_left, true, profile)) {
            counts[first] = static_cast<std::uint8_t>(counts[first] + 2);
            return true;
        }
        counts[first] = static_cast<std::uint8_t>(counts[first] + 2);
    }

    if (groups_left == 0) {
        return false;
    }

    if (counts[first] >= 3) {
        counts[first] = static_cast<std::uint8_t>(counts[first] - 3);
        if (is_standard_agari_recursive(counts, static_cast<std::uint8_t>(groups_left - 1), pair_taken, profile)) {
            counts[first] = static_cast<std::uint8_t>(counts[first] + 3);
            return true;
        }
        counts[first] = static_cast<std::uint8_t>(counts[first] + 3);
    }

    if (profile.sequence_allowed(first) && counts[static_cast<TileType>(first + 1)] != 0 &&
        counts[static_cast<TileType>(first + 2)] != 0) {
        --counts[first];
        --counts[static_cast<TileType>(first + 1)];
        --counts[static_cast<TileType>(first + 2)];
        if (is_standard_agari_recursive(counts, static_cast<std::uint8_t>(groups_left - 1), pair_taken, profile)) {
            ++counts[first];
            ++counts[static_cast<TileType>(first + 1)];
            ++counts[static_cast<TileType>(first + 2)];
            return true;
        }
        ++counts[first];
        ++counts[static_cast<TileType>(first + 1)];
        ++counts[static_cast<TileType>(first + 2)];
    }

    return false;
}

#endif

// A valid standard hand contains at most a pair and four groups. Static
// depth gives the CUDA linker an exact stack bound, including the scorer
// called at a leaf. No device recursion or process-wide stack override.
template <int Remaining, typename Emit>
RIICHI_DEVICE_CALL void enumerate_standard_recursive(
    TileCounts& counts, const RuleProfile& profile, Decomposition current, Emit& output) noexcept {
    TileType first = kInvalidTile;
    for (TileType type = 0; type < kTileTypeCount; ++type) {
        if (counts[type] != 0) {
            first = type;
            break;
        }
    }

    if (first == kInvalidTile) {
        if (current.pair != kInvalidTile && current.group_count == 4) {
            output(current);
        }
        return;
    }

    if constexpr (Remaining > 0) {
        if (current.pair == kInvalidTile && counts[first] >= 2) {
            auto next = current;
            next.pair = first;
            counts[first] = static_cast<std::uint8_t>(counts[first] - 2);
            enumerate_standard_recursive<Remaining-1>(counts, profile, next, output);
            counts[first] = static_cast<std::uint8_t>(counts[first] + 2);
        }

        if (current.group_count == 4) {
            return;
        }

        if (counts[first] >= 3) {
            auto next = current;
            next.groups[next.group_count++] = Group{.kind = MeldKind::Triplet, .tile = first, .open = false};
            counts[first] = static_cast<std::uint8_t>(counts[first] - 3);
            enumerate_standard_recursive<Remaining-1>(counts, profile, next, output);
            counts[first] = static_cast<std::uint8_t>(counts[first] + 3);
        }

        if (profile.sequence_allowed(first) && counts[static_cast<TileType>(first + 1)] != 0 &&
            counts[static_cast<TileType>(first + 2)] != 0) {
            auto next = current;
            next.groups[next.group_count++] = Group{.kind = MeldKind::Sequence, .tile = first, .open = false};
            --counts[first];
            --counts[static_cast<TileType>(first + 1)];
            --counts[static_cast<TileType>(first + 2)];
            enumerate_standard_recursive<Remaining-1>(counts, profile, next, output);
            ++counts[first];
            ++counts[static_cast<TileType>(first + 1)];
            ++counts[static_cast<TileType>(first + 2)];
        }
    }
}

[[nodiscard]] bool group_contains(const Group& group, TileType tile) noexcept {
    if (group.kind == MeldKind::Sequence) {
        return same_suit(group.tile, tile) && tile >= group.tile && tile <= group.tile + 2;
    }
    return group.tile == tile;
}

}  // namespace

#ifndef __CUDACC_RTC__
void fill_discard_tables(std::span<std::uint64_t, kDiscardTableSize> out) {
    for (std::uint32_t code = 0; code < kSuitedCodes; ++code) {
        out[code] = suit_states(code, 0x7f);
    }
    for (std::uint32_t code = 0; code < kHonorCodes; ++code) {
        out[kSuitedCodes + code] = suit_states(code, 0);
    }
    auto end = std::copy(frontier.join.begin(), frontier.join.end(),
                         out.begin() + kSuitedCodes + kHonorCodes);
    std::copy(frontier.better.begin(), frontier.better.end(), end);
}

#endif

TileCounts tile_counts(std::span<const Tile> tiles) noexcept {
    TileCounts counts{};
    for (const auto tile : tiles) {
        if (tile.valid()) {
            ++counts[tile.type];
        }
    }
    return counts;
}

std::uint8_t logical_meld_tile_count(const Meld& meld) noexcept {
    return meld.kind == MeldKind::Quad ? 3 : 3;
}

bool meld_is_valid(const Meld& meld, const RuleProfile& profile) noexcept {
    if (!profile.tile_enabled(meld.tile) ||
        (meld.kind != MeldKind::Sequence && meld.kind != MeldKind::Triplet &&
         meld.kind != MeldKind::Quad)) {
        return false;
    }
    if (meld.kind == MeldKind::Sequence) {
        return profile.sequence_allowed(meld.tile) && meld.red_count <= 1;
    }
    return meld.red_count <= 1;
}

bool hand_is_closed(std::span<const Meld> melds) noexcept {
    return std::none_of(melds.begin(), melds.end(), [](const Meld& meld) { return meld.open; });
}

std::uint16_t combined_count_for_type(
    TileType type, const TileCounts& concealed, std::span<const Meld> melds) noexcept {
    if (type >= kTileTypeCount) {
        return 0;
    }
    auto count = static_cast<std::uint16_t>(concealed[type]);
    for (const auto& meld : melds) {
        if (meld.kind == MeldKind::Sequence) {
            if (type >= meld.tile && type <= meld.tile + 2 && same_suit(type, meld.tile)) {
                ++count;
            }
        } else if (meld.tile == type) {
            count = static_cast<std::uint16_t>(count + (meld.kind == MeldKind::Quad ? 4 : 3));
        }
    }
    return count;
}

bool HandAnalyzer::has_valid_inventory(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    if (melds.size() > 4) {
        return false;
    }
    for (const auto& meld : melds) {
        if (!meld_is_valid(meld, profile)) {
            return false;
        }
    }
    for (TileType type = 0; type < kTileTypeCount; ++type) {
        if (profile.copies[type] > 4 ||
            combined_count_for_type(type, concealed, melds) > profile.copies[type]) {
            return false;
        }
    }
    return true;
}

RIICHI_DEVICE_CALL int HandAnalyzer::shanten(const TileCounts& concealed, std::span<const Meld> melds,
                           const RuleProfile& profile) noexcept {
    const auto size = count_tiles(concealed) + 3*melds.size();
    if (!profile.is_valid() || !has_valid_inventory(concealed,melds,profile) || (size != 13 && size != 14)) {
        return 99;
    }
#ifdef __CUDACC_RTC__
    return device_shanten(concealed, static_cast<int>(melds.size()));
#else
    return fast_shanten(concealed,melds.size(),ShantenRules{profile});
#endif
}

#ifndef __CUDACC_RTC__
DiscardAnalysis HandAnalyzer::analyze_discards(const TileCounts& concealed, std::span<const Meld> melds,
                                               const TileCounts& visible, const RuleProfile& profile) noexcept {
    DiscardAnalysis result;
    result.shanten.fill(99);
    if (!profile.is_valid() || !has_valid_inventory(concealed,melds,profile) ||
        count_tiles(concealed)+3*melds.size() != 14) { return result; }
    for (TileType tile = 0; tile < 34; ++tile) {
        if (visible[tile] > profile.copies[tile] ||
            visible[tile] < combined_count_for_type(tile,concealed,melds)) { return result; }
    }
    evaluate_discards(result, concealed, melds.size(), visible, profile);
    return result;
}

int HandAnalyzer::shanten_reference(const TileCounts& concealed, std::span<const Meld> melds,
                           const RuleProfile& profile) noexcept {
    const auto logical_size = count_tiles(concealed) + 3 * melds.size();
    if (!profile.is_valid() || !has_valid_inventory(concealed, melds, profile) ||
        (logical_size != 13 && logical_size != 14)) {
        return 99;
    }
    int best = 8;
    auto counts = concealed;
    shanten_dfs(counts, profile, 0, static_cast<int>(melds.size()), 0, 0, best);
    if (melds.empty()) {
        int pairs = 0;
        int unique = 0;
        int terminals = 0;
        bool terminal_pair = false;
        bool kokushi_enabled = true;
        for (TileType type = 0; type < kTileTypeCount; ++type) {
            unique += concealed[type] > 0;
            pairs += concealed[type] >= 2;
            if (is_terminal_or_honor(type)) {
                kokushi_enabled &= profile.tile_enabled(type);
                terminals += concealed[type] > 0;
                terminal_pair |= concealed[type] >= 2;
            }
        }
        best = std::min(best, 6 - pairs + std::max(0, 7 - unique));
        if (kokushi_enabled) {
            best = std::min(best, 13 - terminals - static_cast<int>(terminal_pair));
        }
    }
    return best;
}

#endif

bool HandAnalyzer::is_standard_agari(
    TileCounts concealed, std::uint8_t fixed_melds, const RuleProfile& profile) noexcept {
    if (fixed_melds > 4) {
        return false;
    }
    const auto needed_concealed = static_cast<std::uint8_t>(2 + 3 * (4 - fixed_melds));
    if (count_tiles(concealed) != needed_concealed) {
        return false;
    }
#ifdef __CUDACC_RTC__
    return (shape_states(concealed, fixed_melds) & (1ULL<<45)) != 0;
#else
    return is_standard_agari_recursive(concealed, static_cast<std::uint8_t>(4 - fixed_melds), false, profile);
#endif
}

bool HandAnalyzer::is_kokushi(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    return has_valid_inventory(concealed, melds, profile) &&
           is_kokushi_with_valid_inventory(concealed, melds, profile);
}

bool HandAnalyzer::is_kokushi_with_valid_inventory(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    if (!melds.empty() || count_tiles(concealed) != 14) {
        return false;
    }

    bool pair_found = false;
    for (TileType type = 0; type < kTileTypeCount; ++type) {
        const bool required = std::find(kKokushiTiles.begin(), kKokushiTiles.end(), type) != kKokushiTiles.end();
        if (required) {
            if (!profile.tile_enabled(type) || concealed[type] == 0 || concealed[type] > 2) {
                return false;
            }
            pair_found = pair_found || concealed[type] == 2;
        } else if (concealed[type] != 0) {
            return false;
        }
    }
    return pair_found;
}

bool HandAnalyzer::is_chiitoitsu(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    return has_valid_inventory(concealed, melds, profile) &&
           is_chiitoitsu_with_valid_inventory(concealed, melds);
}

bool HandAnalyzer::is_chiitoitsu_with_valid_inventory(
    const TileCounts& concealed, std::span<const Meld> melds) noexcept {
    if (!melds.empty() || count_tiles(concealed) != 14) {
        return false;
    }
    std::uint8_t pairs = 0;
    for (const auto count : concealed) {
        if (count == 2) {
            ++pairs;
        } else if (count != 0) {
            return false;
        }
    }
    return pairs == 7;
}

bool HandAnalyzer::is_agari(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    if (!has_valid_inventory(concealed, melds, profile)) {
        return false;
    }
    return is_agari_with_valid_inventory(concealed, melds, profile);
}

RIICHI_DEVICE_CALL bool HandAnalyzer::is_agari_with_valid_inventory(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
#ifdef __CUDACC_RTC__
    return device_agari(concealed, static_cast<int>(melds.size()));
#else
    return is_kokushi_with_valid_inventory(concealed, melds, profile) ||
           is_chiitoitsu_with_valid_inventory(concealed, melds) ||
           is_standard_agari(concealed, static_cast<std::uint8_t>(melds.size()), profile);
#endif
}

RIICHI_DEVICE_CALL WaitSet HandAnalyzer::winning_tiles(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    WaitSet waits;
    if (!has_valid_inventory(concealed, melds, profile)) {
        return waits;
    }

#ifdef __CUDACC_RTC__
    return device_waits(concealed, melds, profile.mahjax);
#else
    for (TileType candidate = 0; candidate < kTileTypeCount; ++candidate) {
        // MahJax Hand.can_ron tests the concealed counts only. This matters
        // for structural tenpai at exhaustion, even with all four copies out.
        const auto held = profile.mahjax ? concealed[candidate] : combined_count_for_type(candidate, concealed, melds);
        if (!profile.tile_enabled(candidate) || held >= profile.copies[candidate]) {
            continue;
        }
        auto completed = concealed;
        ++completed[candidate];
        if (is_agari_with_valid_inventory(completed, melds, profile)) {
            waits.set(candidate);
        }
    }
    return waits;
#endif
}

bool HandAnalyzer::is_tenpai(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    return winning_tiles(concealed, melds, profile).any();
}

#ifdef __CUDACC_RTC__
template <typename Emit>
void HandAnalyzer::visit(const TileCounts& concealed, std::span<const Meld> melds,
                         const RuleProfile& profile, Emit& emit) noexcept {
#else
DecompositionList HandAnalyzer::enumerate(
    const TileCounts& concealed, std::span<const Meld> melds, const RuleProfile& profile) noexcept {
    DecompositionList result;
    auto emit = [&result](const Decomposition& d) { static_cast<void>(result.push_back(d)); };
#endif
    if (has_valid_inventory(concealed, melds, profile) &&
        is_agari_with_valid_inventory(concealed, melds, profile)) {
        if (is_kokushi_with_valid_inventory(concealed, melds, profile)) {
            emit(Decomposition{.shape = HandShape::ThirteenOrphans});
        } else {
            // A seven-pairs hand can also have a more valuable standard shape.
            if (is_chiitoitsu_with_valid_inventory(concealed, melds)) {
                emit(Decomposition{.shape = HandShape::SevenPairs});
            }
            Decomposition initial{};
            for (const auto& meld : melds) {
                initial.groups[initial.group_count++] =
                    Group{.kind = meld.kind, .tile = meld.tile, .open = meld.open};
            }
            auto working = concealed;
            enumerate_standard_recursive<5>(working, profile, initial, emit);
        }
    }
#ifndef __CUDACC_RTC__
    return result;
#endif
}

WinPlacementList HandAnalyzer::winning_tile_placements(
    const Decomposition& decomposition, TileType winning_tile) noexcept {
    WinPlacementList placements;
    if (decomposition.shape != HandShape::Standard || winning_tile >= kTileTypeCount ||
        decomposition.group_count > decomposition.groups.size()) {
        return placements;
    }

    if (decomposition.pair == winning_tile) {
        static_cast<void>(placements.push_back(WinPlacement{.wait = WaitShape::Tanki, .group_index = 4}));
    }

    for (std::uint8_t index = 0; index < decomposition.group_count; ++index) {
        const auto& group = decomposition.groups[index];
        if (!group_contains(group, winning_tile) || group.open) {
            continue;
        }
        if (group.kind == MeldKind::Triplet) {
            static_cast<void>(placements.push_back(WinPlacement{.wait = WaitShape::Shanpon, .group_index = index}));
            continue;
        }
        if (group.kind != MeldKind::Sequence) {
            continue;
        }

        const auto offset = static_cast<std::uint8_t>(winning_tile - group.tile);
        const auto start_rank = rank_of(group.tile);
        WaitShape wait = WaitShape::Ryanmen;
        if (offset == 1) {
            wait = WaitShape::Kanchan;
        } else if ((offset == 0 && start_rank == 7) || (offset == 2 && start_rank == 1)) {
            wait = WaitShape::Penchan;
        }
        static_cast<void>(placements.push_back(WinPlacement{.wait = wait, .group_index = index}));
    }
    return placements;
}

}  // namespace riichi
