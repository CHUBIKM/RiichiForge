// NVRTC compiles the same four-player transition, yaku and settlement sources
// as the CPU reference. No host game state or Python callbacks in a rollout.
#include "device/types.cuh"
#include "src/tile.cpp"
#include "src/rules.cpp"
#include "src/wall.cpp"
#include "src/hand.cpp"
#include "src/scoring.cpp"
#include "src/game.cpp"
#include "src/match.cpp"
#include "src/observation.cpp"
#include "riichi/policy_frame.hpp"

#include "device/lane.cuh"
#include "device/paired.cuh"
#ifdef RIICHI_MAHJAX
#include "device/differential.cuh"
#endif
namespace riichi {
#ifdef RIICHI_MAHJAX
using ActiveLane = MahjaxLane;
#else
using ActiveLane = Lane;
#endif
extern "C" __global__ void setup(const U64 *lut, int *size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kDiscardTableSize)
        shape_table[i] = lut[i];
    if (!i)
        *size = sizeof(ActiveLane);
}
extern "C" __global__ void reset(ActiveLane *states, unsigned *frames, int n, U64 seed, long long first,
                                 int policy, const signed char *deck, const int *dealer) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    ActiveLane &l = states[i];
    l = ActiveLane{};
    l.start(seed, first + i, deck ? deck + i * 136 : nullptr, dealer ? dealer[i] : -1);
    l.seek(policy);
    if (frames)
        l.emit(frames + i * 96);
}
extern "C" __global__ void step(ActiveLane *states, unsigned *frames, const long long *actions, int n,
                                int policy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto &l = states[i];
    if (!l.error && !l.match.finished()) {
        auto a = actions[i];
        if (a < 0 || a >= l.count())
            l.error = 7;
        else
            l.choose(int(a), policy);
    }
    l.emit(frames + i * 96);
}
extern "C" __global__ void summarize(const ActiveLane *states, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        states[i].stats(out + 32 * i);
}

// Random legal action per external call. Includes forced turns and permits
// passing a win. Sum rewards (zero-sum) is insufficient to detect no-ops.
extern "C" __global__ void random_steps(ActiveLane *states, int n, int steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    ActiveLane &l = states[i];
    for (int k = 0; k < steps && !l.error && !l.match.finished(); ++k) {
        unsigned x = hand_seed(l.root ^ 0xaa71eb163e5999f1ULL, l.decisions) >> 32;
        l.choose(__umulhi(x, unsigned(l.count())), false);
    }
}
} // namespace riichi

#ifdef RIICHI_MAHJAX
extern "C" __global__ void step_ids(riichi::MahjaxLane *states, unsigned *frames,
                                     const long long *actions, int n, int policy,
                                     const signed char *walls, int capacity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto &l = states[i];
    if (!l.error && !l.match.finished()) {
        auto a = actions[i];
        l.choose(a >= 0 && a < 87 ? l.index(int(a)) : -1, policy,
                 walls ? walls + i * 136 * capacity : nullptr, capacity);
    }
    l.emit(frames + i * 96);
}
extern "C" __global__ void check_matches(riichi::MahjaxLane *states, int n, const signed char *walls,
                                         int capacity, const int *trace, int width, const int *lengths,
                                         const int *final, int *out, int expert) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        riichi::compare_match(states[i], walls + i*136*capacity, capacity, lengths[i],
                              trace + i*width*24, final + i*4, out + i*26, expert);
}
extern "C" __global__ void replay_matches(riichi::MahjaxLane *states, int n, const signed char *walls,
                                           int capacity, const int *actions, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) riichi::replay_match(states[i], walls+i*136*capacity, capacity, actions+i*width, width);
}
extern "C" __global__ void timed_matches(riichi::MahjaxLane *states, int n, const signed char *walls,
                                         int capacity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) riichi::timed_match(states[i], walls + i*136*capacity, capacity);
}
#else
extern "C" __global__ void paired_steps(riichi::ActiveLane *states, int n, int steps, unsigned seed,
                                        unsigned *out, signed char *trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        riichi::paired(states[i], i, steps, seed, out, trace);
}

#endif

// Differential-test public 13/14-tile hand analysis including special shapes.
extern "C" __global__ void check_shapes(const unsigned char *counts, unsigned long long *output, int n) {
    using namespace riichi;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    TileCounts x{};
    for (int t = 0; t < 34; ++t)
        x[t] = counts[i * 34 + t];
    auto rules = RuleProfile::mahjong_soul_four_player();
    auto *r = output + 3 * i;
    r[0] = HandAnalyzer::shanten(x, {}, rules) + 1;
    r[1] = HandAnalyzer::is_agari(x, {}, rules);
    r[2] = HandAnalyzer::winning_tiles(x, {}, rules).bits;
}

#ifdef RIICHI_MAHJAX
#include "device/vector.cuh"
// A null mask resets all lanes. The caller keeps the outgoing transition
// statistics when auto-reset runs on the device.
extern "C" __global__ void vector_reset(riichi::MahjaxLane *lanes,unsigned *frames,int *stats,int n,
        riichi::U64 seed,int advance,int soul,int length,const bool *mask,
        const signed char *deck,const int *dealer) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || (mask && !mask[i])) return;
    riichi::start_lane(lanes[i],i,n,seed,advance,soul,length,deck,dealer);
    riichi::public_row(lanes[i],frames+96*i,stats+32*i);
}

extern "C" __global__ void vector_step(riichi::MahjaxLane *lanes,unsigned *frames,int *stats,int n,
                                         const long long *actions,int limit) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    riichi::step_lane(lanes[i],actions[i],limit);
    riichi::public_row(lanes[i],frames+96*i,stats+32*i);
}

extern "C" __global__ void vector_privileged(const riichi::MahjaxLane *lanes,int *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) riichi::privileged_row(lanes[i],out+182*i);
}
#endif
