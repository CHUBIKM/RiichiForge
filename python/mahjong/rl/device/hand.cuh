// Inside riichi's private hand namespace. Four-player inventory, including
// the red fives. The CPU-generated immutable table is uploaded once.
__device__ std::uint64_t shape_table[kDiscardTableSize];

__forceinline__ std::uint64_t join_shapes(std::uint64_t a, std::uint64_t b) {
    if (a > b)
        std::swap(a, b);
    std::uint64_t v = 0;
    while (a) {
        int i = __ffsll(a) - 1;
        v |= (b & shape_table[kSuitedCodes + kHonorCodes + i]) << i;
        a &= a - 1;
    }
    return v;
}
__forceinline__ std::uint64_t shape_states(const TileCounts &hand, int fixed) {
    unsigned codes[4] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int i = (s == 3 ? 6 : 8); i >= 0; --i)
            codes[s] = 5 * codes[s] + hand[s * 9 + i];
    }
    auto left = join_shapes(shape_table[codes[0]], shape_table[codes[1]]);
    auto right = join_shapes(shape_table[codes[2]], shape_table[kSuitedCodes + codes[3]]);
    return join_shapes(join_shapes(left, right), 1ULL << (5 * fixed));
}
int device_shanten(const TileCounts &hand, int fixed) {
    auto states = shape_states(hand, fixed);
    int v = -1;
    while (v < 8 && !(states & shape_table[kSuitedCodes + kHonorCodes + 50 + v + 1]))
        ++v;
    if (!fixed) {
        int pairs = 0, unique = 0, orphan = 0, paired = 0;
        for (int i = 0; i < 34; ++i) {
            pairs += hand[i] >= 2;
            unique += hand[i] != 0;
            orphan += is_terminal_or_honor(i) && hand[i] != 0;
            paired |= is_terminal_or_honor(i) && hand[i] >= 2;
        }
        v = min(v, min(6 - pairs + max(0, 7 - unique), 13 - orphan - paired));
    }
    return v;
}

// Exactly 14 - 3*fixed tiles. Each suit must be complete, and exactly
// one must contain the pair. Red counts are already folded into the type.
__forceinline__ bool device_agari(const TileCounts &hand, int fixed) {
    int pairs = 0, orphans = 0, total = 0;
    unsigned code[4] = {};
#pragma unroll
    for (int i = 33; i >= 0; --i) {
        int x = hand[i];
        total += x;
        code[i / 9] = 5 * code[i / 9] + x;
        pairs += x == 2;
        orphans += is_terminal_or_honor(i) && x;
    }
    if (total + fixed * 3 != 14)
        return false;
    if (!fixed && (pairs == 7 || (orphans == 13 && pairs == 1)))
        return true;
    // In a 14 tile hand the mod-3 residue identifies the suit of the
    // only possible pair. Require the exact bit for its whole tile count.
    int heads = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int n = 0;
#pragma unroll
        for (int j = 0; j < (s == 3 ? 7 : 9); ++j)
            n += hand[s * 9 + j];
        int mod = n % 3;
        if (mod == 1)
            return false;
        heads += mod == 2;
        if (!(shape_table[code[s] + (s == 3 ? kSuitedCodes : 0)] &
              (1ULL << (5 * (n / 3) + (mod == 2 ? 25 : 0)))))
            return false;
    }
    return heads == 1;
}

__noinline__ WaitSet device_waits(const TileCounts &hand, std::span<const Meld> melds, bool structural) {
    WaitSet out;
    const int fixed = melds.size();
    unsigned code[4] = {};
    int pairs = 0, orphans = 0, total = 0;
#pragma unroll
    for (int i = 33; i >= 0; --i) {
        int x = hand[i];
        code[i / 9] = code[i / 9] * 5 + x;
        total += x;
        pairs += x == 2;
        orphans += is_terminal_or_honor(i) && x;
    }
    if (total + fixed * 3 != 13)
        return out;
    code[3] += kSuitedCodes;
    const auto a = shape_table[code[0]], b = shape_table[code[1]], c = shape_table[code[2]],
               d = shape_table[code[3]];
    const auto left = join_shapes(join_shapes(a, b), 1ULL << (5 * fixed));
    const auto right = join_shapes(join_shapes(c, d), 1ULL << (5 * fixed));
    // Complement to (one head, four groups, no partials). Disallow
    // carries from the partial field by masking it out on both sides.
    constexpr auto full = 0x210842108421ULL; // bits 0,5,...,45
    const unsigned long long rest[4] = {join_shapes(right, b), join_shapes(right, a),
                                        join_shapes(left, d), join_shapes(left, c)};
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const auto need = (__brevll(rest[s]) >> 18) & full;
        unsigned pow = 1;
#pragma unroll 1
        for (int j = 0; j < (s == 3 ? 7 : 9); ++j, pow *= 5) {
            int i = 9 * s + j;
            if (hand[i] >= 4)
                continue;
            bool win = (need & shape_table[code[s] + pow]) != 0;
            if (!fixed)
                win |= (pairs == 6 && hand[i] == 1) ||
                       (is_terminal_or_honor(i) && orphans + (hand[i] == 0) == 13 &&
                        pairs + (hand[i] == 1) == 1);
            if (win && (structural || !fixed || combined_count_for_type(i, hand, melds) < 4))
                out.set(i);
        }
    }
    return out;
}
