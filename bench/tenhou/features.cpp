// Reconstruct only the acting seat's hand and legal IDs from verified games.
// IDs, future tiles, opponent hands, and payoffs are never policy inputs.
#include "device/mahjax.cuh"

extern "C" int encode(int workers, int n, const int *index, const signed char *decks,
                      const unsigned char *actions, const int *expected, unsigned char *x) {
    int errors = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4) reduction(+ : errors)
    for (int g = 0; g < n; ++g) {
        const int *ix = index + 4*g;
        auto walls = decks + 136*ix[0];
        riichi::MahjaxLane lane;
        lane.start(0,0,walls,0);
        lane.seek(false);
        for (int k = ix[2]; k < ix[3] && !lane.error && !lane.match.finished(); ++k) {
            auto row = x + 124LL*k;
            for (auto t : lane.match.game().player(lane.seat).concealed)
                ++row[riichi::tile_code(t)];
            for (int i=0; i<lane.count(); ++i)
                row[37+lane.ids[i]] = 1;
            lane.choose(lane.index(actions[k]),false,walls,ix[1]-ix[0]);
        }
        auto y = expected+7*g;
        errors += lane.error || !lane.match.finished() || lane.decisions!=y[1] || lane.hands!=y[2];
        for (int p=0; p<4; ++p)
            errors += lane.match.game().player(p).points!=y[3+p];
    }
    return errors;
}
