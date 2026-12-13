#include "device/differential.cuh"
#include <chrono>
#include <vector>
using namespace riichi;
extern "C" double run(int n, int workers, int width, int capacity, unsigned seed, int expert,
                      const signed char *decks, const int *trace, const int *lengths, const int *final,
                      int *out, int *stats, int timed, const int *actions) {
    std::vector<MahjaxLane> lanes(n);
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int i = 0; i < n; ++i) {
        lanes[i].start(seed, i, decks + 136 * i * capacity, trace[24 * i * width + 5]);
        lanes[i].seek(false);
    }
    auto t = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
    for (int i = 0; i < n; ++i) {
        auto walls = decks + 136 * i * capacity;
        if (timed && actions)
            replay_match(lanes[i], walls, capacity, actions + i * width, width);
        else if (timed)
            timed_match(lanes[i], walls, capacity);
        else
            compare_match(lanes[i], walls, capacity, lengths[i], trace + 24 * i * width, final + 4 * i,
                          out + 26 * i, expert);
    }
    double duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    for (int i = 0; i < n; ++i)
        lanes[i].stats(stats + 32 * i);
    return duration;
}
