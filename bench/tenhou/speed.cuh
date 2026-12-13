// Same packed offsets and validated 8-bit action IDs on host and device.
#ifndef __CUDACC_RTC__
#include "device/mahjax.cuh"
#endif
namespace riichi {
inline void play_tape(MahjaxLane &lane, const int *ix, const signed char *decks,
                      const unsigned char *actions, int *out) {
    const auto *walls = decks + 136 * ix[0];
    const int capacity = ix[1] - ix[0];
    lane.start(0, 0, walls, 0);
    lane.seek(false);
    for (int i = ix[2]; i < ix[3] && !lane.error && !lane.match.finished(); ++i)
        lane.choose(lane.index(actions[i]), false, walls, capacity);
    out[0] = lane.error || !lane.match.finished();
    out[1] = lane.decisions;
    out[2] = lane.hands;
    for (int p = 0; p < 4; ++p)
        out[3+p] = lane.match.game().player(p).points;
}
} // namespace riichi

#ifdef __CUDACC_RTC__
extern "C" __global__ void timed_tenhou(riichi::MahjaxLane *states, int n,
                                        const int *ix, const signed char *decks,
                                        const unsigned char *actions, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    states[i] = riichi::MahjaxLane{};
    riichi::play_tape(states[i], ix+4*i, decks, actions, out+7*i);
}
#else
extern "C" void timed_tenhou(int workers, int n, const int *ix, const signed char *decks,
                             const unsigned char *actions, int *out) {
#pragma omp parallel for num_threads(workers) schedule(dynamic,4)
    for (int i=0; i<n; ++i) {
        riichi::MahjaxLane lane;
        riichi::play_tape(lane, ix+4*i, decks, actions, out+7*i);
    }
}
#endif
