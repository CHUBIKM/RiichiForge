// NVRTC benchmark-only header. The original functions stay available as
// optimized_agari and optimized_waits, in the same anonymous namespace.
#define device_agari optimized_agari
#define device_waits optimized_waits
#include "device/original_hand.cuh"
#undef device_agari
#undef device_waits

__forceinline__ bool device_agari(const TileCounts &hand, int fixed) {
#ifdef GENERAL_AGARI
    int total = 3 * fixed;
    for (int i = 0; i < 34; ++i)
        total += hand[i];
    return total == 14 && device_shanten(hand, fixed) == -1;
#else
    return optimized_agari(hand, fixed);
#endif
}

__noinline__ WaitSet device_waits(const TileCounts &hand, std::span<const Meld> melds,
                                   bool structural) {
#ifdef ENUMERATE_WAITS
    WaitSet out;
    auto completed = hand;
    for (int i = 0; i < 34; ++i) {
        if (hand[i] >= 4 || (!structural && combined_count_for_type(i, hand, melds) >= 4))
            continue;
        ++completed[i];
        if (optimized_agari(completed, melds.size()))
            out.set(i);
        --completed[i];
    }
    return out;
#else
    return optimized_waits(hand, melds, structural);
#endif
}
