// Four-seat synthetic demonstrations. All action scoring uses only public
// information.
#include "device/mahjax.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>
using namespace riichi;
using Row = std::array<unsigned char, 125>;

namespace {
bool simple(int t) { return t < 27 && t % 9 != 0 && t % 9 != 8; }

struct Route {
  int seat, round;
  bool value(int t) const { return t >= 31 || t == seat || t == round; }
  bool secured(const MeldList &melds) const {
    for (auto m : melds)
      if (m.kind != MeldKind::Sequence && value(m.tile))
        return true;
    return false;
  }
  bool can_tanyao(const MeldList &melds) const {
    for (auto m : melds)
      if (!simple(m.tile) ||
          (m.kind == MeldKind::Sequence && !simple(m.tile + 2)))
        return false;
    return true;
  }
};

TileCounts known(const TileCounts &hand, const MeldList &melds) {
  TileCounts seen{};
  for (int i = 0; i < 34; ++i)
    seen[i] = combined_count_for_type(i, hand, melds.span());
  return seen;
}

int outside(const TileCounts &hand) {
  int n = 0;
  for (int t = 0; t < 34; ++t)
    if (!simple(t))
      n += hand[t];
  return n;
}

// Project each legal claim, including its best legal subsequent discard. Never
// peek at a replacement draw.
int respond(const MahjaxLane &l, const Route &r, const PlayerState &p,
            const TileCounts &hand) {
  const auto &g = l.match.game();
  const int offered = g.pending_tile()->type;
  const int before = HandAnalyzer::shanten(hand, p.melds.span(), g.profile());
  int choice = l.index(84);
  std::tuple<int, int, int, int> best{99, 0, 0, 0};
  for (int i = 0; i < l.count(); ++i) {
    const auto a = l.reactions[i];
    if (a.kind == ReactionKind::Pass)
      continue;
    auto after = hand;
    auto melds = p.melds;
    bool chi = a.kind == ReactionKind::Chi;
    bool kan = a.kind == ReactionKind::OpenKan;
    if (chi) {
      for (int t = a.chi_start; t < a.chi_start + 3; ++t)
        if (t != offered)
          --after[t];
      if (!melds.push_back({MeldKind::Sequence, a.chi_start, true}))
        return -1;
    } else {
      after[offered] -= kan ? 3 : 2;
      if (!melds.push_back({kan ? MeldKind::Quad : MeldKind::Triplet,
                            TileType(offered), true}))
        return -1;
    }
    const bool value = r.secured(melds);
    const int bad = outside(after);
    if (!value && (!r.can_tanyao(melds) || bad > 2))
      continue;
    if (kan) {
      // Avoid opening a hand solely for an extra dora indicator.
      if ((value || (!p.melds.empty() && bad == 0)) &&
          HandAnalyzer::shanten(after, melds.span(), g.profile()) <= before)
        return i;
      continue;
    }
    auto analysis = HandAnalyzer::analyze_discards(
        after, melds.span(), known(after, melds), g.profile());
    for (int t = 0; t < 34; ++t) {
      if (!after[t] || t == offered)
        continue;
      if (chi && t / 9 == offered / 9 &&
          ((offered == a.chi_start && t == offered + 3) ||
           (offered == a.chi_start + 2 && t == offered - 3)))
        continue;
      int sh = analysis.shanten[t], live = analysis.ukeire[t];
      if (sh >= 99 || live == 0)
        continue;
      if (!value && (bad - int(!simple(t)) > std::min(sh, 1)))
        continue;
      bool new_value = !chi && r.value(offered);
      if (sh >= before && !(new_value && before >= 2 && sh == before))
        continue;
      auto rank = std::tuple{sh, -live, -int(a.use_red), int(l.ids[i])};
      if (rank < best) {
        best = rank;
        choice = i;
      }
    }
  }
  return choice;
}

int teacher(const MahjaxLane &l) {
  if (l.count() == 1)
    return 0;
  for (int target : {74, 73, 72}) {
    int i = l.index(target);
    if (i >= 0)
      return i;
  }
  const auto &g = l.match.game();
  const auto &p = g.player(l.seat);
  const auto hand = tile_counts(p.concealed.span());
  const Route route{kEast + (l.seat + 4 - g.dealer()) % 4, g.round_wind()};
  if (g.phase() == Phase::Reaction)
    return respond(l, route, p, hand);
  auto d = HandAnalyzer::analyze_discards(hand, p.melds.span(),
                                          known(hand, p.melds), g.profile());
  bool need_simple =
      !p.melds.empty() && !route.secured(p.melds) && outside(hand);
  auto best = std::tuple{99, 99, 0, 0, 0, 0};
  int choice = -1;
  for (int i = 0; i < l.count(); ++i) {
    int id = l.ids[i];
    if (id > 36 && id != 71)
      continue;
    auto tile = l.turns[i].tile;
    int t = tile.type;
    int edge = t >= 27 ? -1 : std::min(t % 9, 8 - t % 9);
    auto rank = std::tuple{int(need_simple && simple(t)),
                           d.shanten[t],
                           -int(d.ukeire[t]),
                           edge,
                           int(tile.red),
                           id};
    if (rank < best) {
      best = rank;
      choice = i;
    }
  }
  return choice;
}
} // namespace
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  const int n = std::atoi(argv[1]);
  const auto seed = std::strtoull(argv[2], nullptr, 10);
  if (n < 1 || n > 8192)
    return 3;
  std::vector<std::vector<Row>> records(n);
  long long wins = 0, hands = 0, prompts = 0;
  int errors = 0;
#pragma omp parallel for schedule(dynamic, 8)                                  \
    reduction(+ : wins, hands, prompts, errors)
  for (int i = 0; i < n; ++i) {
    MahjaxLane lane;
    lane.start(seed, i);
    lane.seek(false);
    auto &rows = records[i];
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
    errors +=
        lane.error || !lane.match.finished() || !lane.match.settlement().valid;
    wins += lane.hist[1] + lane.hist[2];
    hands += lane.hands;
    prompts += rows.size();
  }
  if (errors)
    return 4;
  std::fprintf(stderr, "%lld %lld %lld\n", hands, wins, prompts);
  for (const auto &rows : records)
    if (std::fwrite(rows.data(), sizeof(Row), rows.size(), stdout) !=
        rows.size())
      return 5;
  return std::fflush(stdout) != 0;
}
