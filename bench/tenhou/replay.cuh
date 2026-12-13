// Benchmark-only replay on the same MahjaxLane used by the environment.
// No score corrections, illegal-action fallbacks or resynchronization.
#ifdef __CUDACC_RTC__
#define TENHOU_DEVICE __device__
#else
#include "device/mahjax.cuh"
#define TENHOU_DEVICE
#endif

namespace riichi {
// report = failure, exact hands, prompts, passes, observed, expected, mask
// digest, confirmations. Meta row: round/dealer/honba/sticks, 4 initial + 4
// resulting scores, outcome, winners, target, indicators, live draws, rinshan
// draws, tape offset and count.
TENHOU_DEVICE inline void play_log(MahjaxLane &l, const int *bounds,
                                   const signed char *decks, const int *meta,
                                   const unsigned char *tape, int *r,
                                   const int *span, unsigned *steps) {
  const int first = bounds[0], n = bounds[1] - first;
  const auto *walls = decks + first * 136;
  l.start(0, 0, walls, 0);
  l.seek(false);
  unsigned hash = 2166136261u;
  for (int h = 0; h < n; ++h) {
    const auto *m = meta + 20 * (first + h);
    auto &g = l.match.game();
    if (l.error || l.match.finished() || l.hands != h) {
      r[0] = 1;
      r[4] = l.error;
      return;
    }
    const int header[] = {l.match.round_index() * 4 + l.match.hand_index(),
                          g.dealer(),
                          g.honba(),
                          g.riichi_sticks(),
                          g.player(0).points,
                          g.player(1).points,
                          g.player(2).points,
                          g.player(3).points};
    for (int j = 0; j < 8; ++j) {
      if (header[j] != m[j]) {
        r[0] = j < 4 ? 2 : 3;
        r[4] = header[j];
        r[5] = m[j];
        return;
      }
    }
    int pos = 0, ron = 0;
    while (!l.error && !l.match.finished() && l.hands == h) {
      const bool has = pos < m[19];
      const auto *e = tape + 4 * (m[18] + pos);
      int id = has ? e[0] : -1;
      if (g.phase() == Phase::Finished) {
        id = 85; // MahJax's abort confirmation is implicit in MJAI
        ++r[7];
      } else if (g.phase() == Phase::Reaction) {
        if (id == 74 && (e[1] & (1 << l.seat)) && l.index(74) >= 0) {
          if (g.current_player() != e[3]) {
            r[0] = 4;
            return;
          }
          ron |= 1 << l.seat;
          if (ron == e[1])
            ++pos;
        } else if (id >= 75 && id <= 83 && e[1] == l.seat && l.index(74) < 0) {
          if (!g.pending_tile().has_value() ||
              tile_code(*g.pending_tile()) != e[3]) {
            r[0] = 4;
            return;
          }
          ++pos;
        } else {
          id = 84; // omitted reaction
          ++r[3];
        }
      } else {
        if (!has || id == 74 || (id >= 75 && id <= 83) || e[1] != l.seat) {
          r[0] = 5;
          r[4] = l.seat;
          r[5] = has ? e[1] : -1;
          return;
        }
        int draw = g.draw_source() == DrawSource::None
                       ? 255
                       : tile_code(WallReplay::drawn(g));
        if (draw != e[2]) {
          r[0] = 6;
          r[4] = draw;
          r[5] = e[2];
          return;
        }
        ++pos;
      }
      int index = l.index(id);
      if (index < 0) {
        r[0] = 7;
        r[4] = l.seat;
        r[5] = id;
        return;
      }
      unsigned words[3];
      l.mask(words);
      if (steps) {
        if (span[0] + r[2] >= span[1]) {
          r[0] = 12;
          return;
        }
        auto *record = steps + 4 * (span[0] + r[2]);
        for (int j = 0; j < 3; ++j)
          record[j] = words[j];
        record[3] = l.seat * 128u + id;
      }
      for (int j = 0; j < 3; ++j)
        hash = (hash ^ words[j]) * 16777619u;
      hash = (hash ^ (l.seat * 128u + id)) * 16777619u;
      r[6] = int(hash);
      ++r[2];
      l.choose(index, false, walls, n);
    }
    if (pos != m[19]) {
      r[0] = 8;
      r[4] = m[19] - pos;
      r[5] = tape[4 * (m[18] + pos)];
      return;
    }
    // seek() reports error 12 if it needs a hand after the last supplied wall.
    if (l.error || l.match.finished() != (h + 1 == n)) {
      r[0] = 9;
      r[4] = l.error;
      r[5] = h + 1 == n;
      return;
    }
    int total = 0, leader = 0;
    for (int p = 0; p < 4; ++p) {
      total += m[8 + p];
      if (m[8 + p] > m[8 + leader])
        leader = p;
    }
    for (int p = 0; p < 4; ++p) {
      int expected = m[8 + p];
      if (h + 1 == n && p == leader)
        expected += 100000 - total;
      if (g.player(p).points != expected) {
        r[0] = 10;
        r[4] = g.player(p).points;
        r[5] = expected;
        return;
      }
    }
    if ((l.hist[1] != (m[12] == 1)) || (l.hist[2] != (m[12] == 2))) {
      r[0] = 11;
      return;
    }
    l.hist[1] = l.hist[2] = 0;
    ++r[1];
  }
}
} // namespace riichi

#ifdef __CUDACC_RTC__
extern "C" __global__ void tenhou_replay(riichi::MahjaxLane *states, int n,
                                         const int *bounds,
                                         const signed char *decks,
                                         const int *meta,
                                         const unsigned char *tape, int *output,
                                         const int *spans, unsigned *steps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  states[i] = riichi::MahjaxLane{};
  riichi::play_log(states[i], bounds + i, decks, meta, tape, output + 8 * i,
                   spans + i, steps);
}
#else
extern "C" void tenhou_replay(int n, int workers, const int *bounds,
                              const signed char *decks, const int *meta,
                              const unsigned char *tape, int *output,
                              const int *spans, unsigned *steps) {
#pragma omp parallel for num_threads(workers) schedule(dynamic, 8)
  for (int i = 0; i < n; ++i) {
    riichi::MahjaxLane lane;
    riichi::play_log(lane, bounds + i, decks, meta, tape, output + 8 * i,
                     spans + i, steps);
  }
}
#endif
#undef TENHOU_DEVICE
