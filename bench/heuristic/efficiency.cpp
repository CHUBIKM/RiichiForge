// Auxiliary teacher for closed, fast hands. It sees only its own tiles and legal actions.
#include "device/mahjax.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

using namespace riichi;
using Row = std::array<unsigned char, 125>;

static int teacher(const MahjaxLane& lane) {
    if (lane.count() == 1)
        return 0;
    for (int target : {74, 73, 72, 84}) {
        int i = lane.index(target);
        if (i >= 0)
            return i;
    }
    const auto& self = lane.match.game().player(lane.seat);
    const auto hand = tile_counts(self.concealed.span());
    // Count availability relative to the hand, since the student's 124 inputs
    // do not include rivers, opponents or dora. Stay closed until settlement.
    auto d = HandAnalyzer::analyze_discards(hand, {}, hand, RuleProfile::mahjax_red_4p());
    auto best = std::tuple{99, 0, 0, 0, 0};
    int choice = -1;
    for (int i = 0; i < lane.count(); ++i) {
        const int id = lane.ids[i];
        if (id > 36 && id != 71)
            continue;
        const Tile tile = lane.turns[i].tile;
        const int t = tile.type;
        const int edge = t >= 27 ? -1 : std::min(t % 9, 8 - t % 9);
        auto rank = std::tuple{d.shanten[t], -int(d.ukeire[t]), edge, int(tile.red), id};
        if (rank < best) {
            best = rank;
            choice = i;
        }
    }
    return choice;
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    const int n = std::atoi(argv[1]);
    const auto seed = std::strtoull(argv[2], nullptr, 10);
    if (n < 1 || n > 8192)
        return 3;
    std::vector<std::vector<Row>> records(n);
    long long wins = 0, hands = 0, prompts = 0;
    int errors = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+:wins,hands,prompts,errors)
    for (int i = 0; i < n; ++i) {
        MahjaxLane lane;
        lane.start(seed, i);
        lane.seek(false);
        auto& rows = records[i];
        rows.reserve(896);
        while (!lane.error && !lane.match.finished() && rows.size() < 4096) {
            int a = teacher(lane);
            if (a < 0)
                break;
            Row row{};
            for (auto tile : lane.match.game().player(lane.seat).concealed)
                ++row[tile_code(tile)];
            for (int j = 0; j < lane.count(); ++j)
                row[37 + lane.ids[j]] = 1;
            row[124] = lane.ids[a];
            rows.push_back(row);
            lane.choose(a, false);
        }
        errors += lane.error || !lane.match.finished() || !lane.match.settlement().valid;
        wins += lane.hist[1] + lane.hist[2];
        hands += lane.hands;
        prompts += rows.size();
    }
    if (errors)
        return 4;
    std::fprintf(stderr, "%lld %lld %lld\n", hands, wins, prompts);
    for (const auto& rows : records)
        if (std::fwrite(rows.data(), sizeof(Row), rows.size(), stdout) != rows.size())
            return 5;
    return std::fflush(stdout) != 0;
}
