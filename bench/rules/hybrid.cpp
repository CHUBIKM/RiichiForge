// CPU rules with a CUDA learner. Shares the staged 87-ID protocol and
// paired walls with the two device simulators. No Python callback per table.
#include "device/mahjax.cuh"
#include <vector>
using namespace riichi;
using Tables = std::vector<MahjaxLane>;
extern "C" Tables *create_batch(int n) { return new Tables(n); }
extern "C" void destroy_batch(Tables *batch) { delete batch; }
extern "C" int advance_batch(Tables *batch, int workers, unsigned seed, const int *dealer,
                             const signed char *walls, const int *actions, int *output) {
    int errors = 0;
#pragma omp parallel for num_threads(workers) schedule(static) reduction(+ : errors)
    for (int i = 0; i < int(batch->size()); ++i) {
        auto &l = (*batch)[i];
        auto w = walls + i * 136 * 64;
        if (!actions) {
            l = MahjaxLane{};
            l.start(seed, i, w, dealer[i]);
            l.seek(false);
        } else if (!l.match.finished() && !l.error) {
            l.choose(l.index(actions[i]), false, w, 64);
        }
        errors += bool(l.error);
        int *x = output + 130 * i;
        std::fill_n(x, 130, 0);
        auto &g = l.match.game();
        if (!l.match.finished() && !l.error) {
            for (auto tile : g.player(l.seat).concealed)
                ++x[tile_code(tile)];
            for (int j = 0; j < l.count(); ++j)
                x[37 + l.ids[j]] = 1;
            x[124] = l.seat;
        }
        x[125] = l.match.finished();
        for (int p = 0; p < 4; ++p)
            x[126 + p] = g.player(p).points;
    }
    return errors;
}
