#include "riichi/linear_policy.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace riichi::linear {
namespace {

bool is_discard(const TurnAction &a) {
    return a.kind == TurnActionKind::Discard || a.kind == TurnActionKind::RiichiDiscard;
}

bool value_honor(const SeatObservation &v, TileType t) {
    return is_dragon(t) || t == v.round_wind || t == v.seat_wind;
}

struct PublicCounts {
    TileCounts hand, visible, dora{};
    std::array<WaitSet, 4> river{};
    WaitSet recent{};
    int bonus = 0;
    int red = 0;
    int threats = 0;
    int edges = 0;
    std::array<int, 4> suits{};
    std::array<int, 4> open_bonus{};
    std::array<int, 4> flush_suit{-1, -1, -1, -1};
    std::array<int, 4> open_melds{};
    double lead = 0;
    int pairs = 0;
    int position = 1;
    bool last = false;
    double close = 0;
    std::array<WaitSet, 4> early_outside{}, around_reach{}, reach_suji{};

    explicit PublicCounts(const SeatObservation &v)
        : hand(tile_counts(v.concealed.span())), visible(visible_tile_counts(v)) {
        // Both training and duplicate arenas start with seat 0 as East.
        const auto dealer = (v.seat + v.dealer_relative) % 4;
        last = v.round_wind > kSouth || (v.round_wind == kSouth && dealer == 3);
        for (auto n : hand) {
            pairs += n >= 2;
        }
        for (auto t : v.dora_indicators) {
            ++dora[v.profile.dora_successor(t.type)];
        }
        for (auto t : v.concealed) {
            bonus += dora[t.type];
            red += t.red;
            edges += is_terminal_or_honor(t.type);
            ++suits[t.type / 9];
        }
        for (const auto &meld : v.players[0].melds) {
            red += meld.red_count;
            suits[meld.tile / 9] += 3;
            if (meld.kind == MeldKind::Sequence) {
                edges += rank_of(meld.tile) == 1 || rank_of(meld.tile) == 7;
            } else if (is_terminal_or_honor(meld.tile)) {
                edges += 3;
            }
            if (meld.kind == MeldKind::Sequence) {
                bonus += dora[meld.tile] + dora[meld.tile + 1] + dora[meld.tile + 2];
            } else {
                bonus += dora[meld.tile] * (meld.kind == MeldKind::Quad ? 4 : 3);
            }
        }
        bonus += red;
        for (std::size_t p = 0; p < 4; ++p) {
            const auto &player = v.players[p];
            std::size_t index = 0;
            for (auto d : player.river) {
                const auto t = d.tile.type;
                river[p].set(t);
                if (is_suited(t)) {
                    const int rank = rank_of(t);
                    if (index < 6 && rank != 5) {
                        const auto start = static_cast<TileType>(t / 9 * 9);
                        for (TileType j = start; j < start + 9; ++j) {
                            if ((rank < 5 && j < t) || (rank > 5 && j > t)) {
                                early_outside[p].set(j);
                            }
                        }
                    }
                    if (d.riichi_declaration) {
                        if (rank > 1) {
                            around_reach[p].set(t - 1);
                        }
                        if (rank < 9) {
                            around_reach[p].set(t + 1);
                        }
                        if (rank > 3) {
                            reach_suji[p].set(t - 3);
                        }
                        if (rank < 7) {
                            reach_suji[p].set(t + 3);
                        }
                    }
                }
                ++index;
            }
            if (p) {
                if (!player.river.empty()) {
                    recent.set(player.river.back().tile.type);
                }
                threats += player.riichi;
                const int margin = v.players[0].points - player.points;
                position += margin < 0 || (margin == 0 && v.seat + p >= 4);
                if (margin >= 0 && margin <= 4000) {
                    close += 1.0 / 3;
                }
                if (margin < 0 && margin >= -4000) {
                    close -= 1.0 / 3;
                }
                int suit = -1;
                for (auto m : player.melds) {
                    open_melds[p] += m.open;
                    open_bonus[p] += m.red_count;
                    if (m.kind == MeldKind::Sequence) {
                        open_bonus[p] += dora[m.tile] + dora[m.tile + 1] + dora[m.tile + 2];
                    } else {
                        open_bonus[p] += dora[m.tile] * (m.kind == MeldKind::Quad ? 4 : 3);
                    }
                    if (is_suited(m.tile)) {
                        if (suit == -1) {
                            suit = m.tile / 9;
                        } else if (suit != m.tile / 9) {
                            suit = -2;
                        }
                    }
                }
                if (suit >= 0 && open_melds[p] >= 2) {
                    int dumped = 0;
                    for (auto d : player.river) {
                        dumped += d.tile.type / 9 == suit;
                    }
                    if (dumped <= 1) {
                        flush_suit[p] = suit;
                    }
                }
                lead += std::tanh((v.players[0].points - player.points) / 12000.0) / 3;
            }
        }
    }
};

// Number of two-sided paths that are still possible, plus local closed waits
// and pair support. This is a feature, not a calibrated deal-in probability.
double exposure(TileType t, const TileCounts &visible, const WaitSet &safe) {
    if (safe[t]) {
        return 0;
    }
    const int n = 4 - visible[t];
    double risk = n >= 2 ? 0.13 * n : 0;
    if (is_honor(t)) {
        return risk + (n ? 0.05 : 0);
    }
    const int r = rank_of(t);
    for (const int delta : {-1, 1}) {
        const int end = r + 2 * delta;
        if (end < 1 || end > 9) {
            continue;
        }
        const auto first = static_cast<std::size_t>(t + delta);
        const auto second = static_cast<std::size_t>(t + 2 * delta);
        const int other = r + 3 * delta;
        const auto live = (4 - visible[first]) * (4 - visible[second]) / 16.0;
        if (other < 1 || other > 9) {
            risk += 0.22 * live;
        } else if (!safe[static_cast<std::size_t>(t + 3 * delta)]) {
            risk += 0.9 * live;
        }
    }
    if (r > 1 && r < 9) {
        risk += 0.014 * (4 - visible[t - 1]) * (4 - visible[t + 1]);
    }
    return risk + 0.05;
}

// Encode interactions separately for riichi and visible open hands.
// All inputs use only physical copies and ordered public rivers.
void risk_features(Vector &f, const PublicCounts &c, const SeatObservation &v, TileType t, std::size_t p,
                   double risk, const WaitSet &safe, int best, double late) {
    if (safe[t]) {
        return;
    }
    const auto &other = v.players[p];
    const int r = rank_of(t);
    const bool central = r >= 4 && r <= 6;
    const bool suji = is_suited(t) && ((r > 3 && safe[t - 3]) || (r < 7 && safe[t + 3]));
    const auto premium = std::min(3, c.open_bonus[p] + c.dora[t]);
    if (other.riichi) {
        const bool wall =
            is_suited(t) && ((r > 1 && c.visible[t - 1] == 4) || (r < 9 && c.visible[t + 1] == 4));
        f[feature("ready_pressure")] += risk * risk;
        f[feature("ready_premium")] += risk * premium;
        f[feature("ready_honor")] += is_honor(t);
        f[feature("ready_honor_pair")] += is_honor(t) && c.hand[t] >= 2;
        f[feature("ready_pair")] += c.hand[t] >= 2;
        f[feature("ready_central")] += central;
        f[feature("ready_suji")] += suji;
        f[feature("ready_kabe")] += wall;
        f[feature("ready_outside")] += c.early_outside[p][t];
        f[feature("ready_matagisuji")] += c.around_reach[p][t];
        f[feature("ready_decl_suji")] += c.reach_suji[p][t];
        f[feature("ready_dead")] += c.visible[t] >= 3;
        f[feature("ready_live")] += c.visible[t] == 1;
        f[feature("ready_flush")] += c.suits[t / 9] >= 8;
        f[feature("ready_low")] += risk < .5;
        f[feature("ready_late")] += late;
        f[feature("ready_close")] += risk * c.close;
        f[feature("ready_expensive")] += risk * (c.bonus >= 2 && best <= 1);
        f[feature("ready_last")] += risk * c.last * c.lead;
    } else if (c.open_melds[p]) {
        const double pressure = late * c.open_melds[p] / 2;
        const bool value = is_dragon(t) || t == v.round_wind || t == kEast + (p + 4 - v.dealer_relative) % 4;
        f[feature("open_pressure")] += risk * risk * pressure;
        f[feature("open_unsafe")] += pressure;
        f[feature("open_honor")] += pressure * is_honor(t);
        f[feature("open_pair")] += pressure * (c.hand[t] >= 2);
        f[feature("open_central")] += pressure * central;
        f[feature("open_value")] += pressure * (value && c.visible[t] <= 2);
        f[feature("open_outside")] += pressure * c.early_outside[p][t];
        f[feature("open_suji")] += pressure * suji;
        f[feature("open_dealer")] += risk * pressure * (p == v.dealer_relative);
        f[feature("open_terminal")] += pressure * is_terminal(t);
        f[feature("open_last")] += risk * pressure * c.last * c.lead;
        f[feature("open_close")] += risk * pressure * c.close;
        f[feature("open_strong")] += risk * (c.open_melds[p] >= 2 && premium >= 2);
        f[feature("open_cheap")] += pressure * risk * (c.bonus == 0);
        f[feature("open_early_cut")] += risk * (c.open_melds[p] == 1 && late < .5);
        f[feature("open_expensive")] += risk * pressure * (c.bonus >= 2 && best <= 1);
        f[feature("open_river_long")] += risk * (other.river.size() >= 12);
    }
}

struct WaitInfo {
    bool furiten = false;
    double value = 0, outs = 0, yaku = 0, dama = 0, honors = 0;
};

WaitInfo wait_info(const SeatObservation &v, const PublicCounts &c, Tile discard, bool riichi) {
    auto hand = c.hand;
    --hand[discard.type];
    const auto melds = v.players[0].melds.span();
    const auto waits = HandAnalyzer::winning_tiles(hand, melds, v.profile);
    WaitInfo result;
    result.furiten = waits[discard.type] || (waits & c.river[0]).any();
    ScoreContext ctx;
    ctx.round_wind = v.round_wind;
    ctx.seat_wind = v.seat_wind;
    ctx.aka_dora_count = static_cast<std::uint8_t>(c.red - discard.red);
    for (auto t : v.dora_indicators) {
        ctx.dora_indicators[ctx.dora_indicator_count++] = t.type;
    }
    double total = 0;
    for (TileType t = 0; t < 34; ++t) {
        if (!waits[t] || c.visible[t] == 4) {
            continue;
        }
        const int copies = 4 - c.visible[t];
        total += copies;
        ++hand[t];
        ctx.winning_tile = t;
        ctx.riichi = false;
        auto score = Scorer::score(hand, melds, v.profile, ctx);
        if (score.valid) {
            result.yaku += copies;
            result.dama += copies * std::min(2.0, score.basic_points / 2000.0);
        }
        if (is_honor(t)) {
            result.honors += copies;
        }
        if (riichi) {
            ctx.riichi = true;
            score = Scorer::score(hand, melds, v.profile, ctx);
        }
        if (score.valid) {
            result.outs += copies;
            result.value += copies * std::min(2.0, score.basic_points / 2000.0);
        }
        --hand[t];
    }
    if (total > 0) {
        result.value /= total;
        result.yaku /= total;
        result.dama /= total;
    }
    return result;
}
// At one or two shanten, enumerate public improving draws. Keep the widest
// continuation, preferring non-overlap with our discards to break ties.
// Only unseen copies contribute, so overlap here approximates furiten. The
// current tenpai calculation above checks all structural waits instead.
void next_waits(Vector &f, const SeatObservation &v, const PublicCounts &c, const DiscardAnalysis &a,
                Tile tile, bool deep) {
    const auto discard = tile.type;
    const int distance = a.shanten[discard];
    const auto melds = v.players[0].melds.span();
    const bool closed = hand_is_closed(melds);
    const double early = v.live_remaining / 70.0;
    ScoreContext ctx;
    ctx.round_wind = v.round_wind;
    ctx.seat_wind = v.seat_wind;
    for (auto indicator : v.dora_indicators) {
        ctx.dora_indicators[ctx.dora_indicator_count++] = indicator.type;
    }
    double value = 0, dama = 0, ron = 0, weighted = 0;
    auto hand = c.hand;
    auto visible = c.visible;
    --hand[discard];
    auto own = c.river[0];
    own.set(discard);
    double outs = 0, wide = 0, furiten = 0, bonus = 0;
    for (TileType draw = 0; draw < 34; ++draw) {
        if (!a.improving[discard][draw]) {
            continue;
        }
        const auto weight = (4 - visible[draw]) / static_cast<double>(a.ukeire[discard]);
        ++hand[draw];
        ++visible[draw];
        const auto next = HandAnalyzer::analyze_discards(hand, v.players[0].melds.span(), visible, v.profile);
        int best = -1;
        bool blocked = true;
        int lost = 0;
        TileType choice = kInvalidTile;
        for (TileType cut = 0; cut < 34; ++cut) {
            if (next.shanten[cut] != distance - 1) {
                continue;
            }
            const auto &wait = next.improving[cut];
            const bool unsafe = wait[cut] || (wait & own).any();
            const int n = next.ukeire[cut];
            if (std::tuple{n, !unsafe, -c.dora[cut]} > std::tuple{best, !blocked, -lost}) {
                best = n;
                blocked = unsafe;
                lost = c.dora[cut];
                choice = cut;
            }
        }
        if (best >= 0) {
            outs += weight * best;
            wide += weight * (best >= (distance == 1 ? 5 : 16));
            furiten += weight * blocked;
            bonus += weight * (c.dora[draw] - lost);
            if (deep && distance == 1 && best > 0) {
                // Score the widest resulting wait with visible dora only.
                // Unknown future red tiles, ura and ippatsu are not assumed.
                const bool cut_red =
                    hand[choice] == 1 && std::any_of(v.concealed.begin(), v.concealed.end(), [&](auto t) {
                        return t.red && t.type == choice && t != tile;
                    });
                ctx.aka_dora_count = static_cast<std::uint8_t>(c.red - tile.red - cut_red);
                --hand[choice];
                for (TileType win = 0; win < 34; ++win) {
                    if (!next.improving[choice][win]) {
                        continue;
                    }
                    ++hand[win];
                    ctx.winning_tile = win;
                    ctx.riichi = false;
                    const double mass = weight * (4 - visible[win]);
                    auto score = Scorer::score(hand, melds, v.profile, ctx);
                    if (score.valid && !blocked) {
                        dama += mass / best;
                    }
                    if (closed) {
                        ctx.riichi = true;
                        score = Scorer::score(hand, melds, v.profile, ctx);
                    }
                    if (score.valid) {
                        const double points = std::min(2., score.basic_points / 2000.);
                        value += mass * points / best;
                        weighted += mass * points / 5;
                        if (!blocked) {
                            ron += mass / 5;
                        }
                    }
                    --hand[win];
                }
                ++hand[choice];
            }
        }
        --visible[draw];
        --hand[draw];
    }
    if (distance == 2) {
        f[feature("two_step_outs")] = outs / 15;
        f[feature("two_step_wide")] = wide;
        f[feature("two_step_dora")] = bonus;
        f[feature("two_step_early")] = early * outs / 15;
        f[feature("two_step_mass")] = a.ukeire[discard] * outs / 450;
        return;
    }
    if (deep) {
        f[feature("future_value")] = value;
        f[feature("future_ron")] = ron;
        f[feature("future_dama")] = dama;
        f[feature("future_wide_value")] = weighted;
        f[feature("future_mass")] = weighted * a.ukeire[discard] / 15;
        f[feature("future_value_early")] = early * value;
        f[feature("future_outs_open")] = closed ? 0 : ron;
        f[feature("future_points_trailing")] = value * c.lead;
    }
    f[feature("next_outs")] = outs / 5;
    f[feature("next_wide")] = wide;
    f[feature("next_furiten")] = furiten;
    f[feature("next_dora")] = bonus;
    f[feature("next_outs_early")] = outs / 5 * (v.live_remaining / 70.0);
}
} // namespace

std::size_t baseline(const SeatObservation &v, std::span<const TurnAction> actions) {
    const auto a = HandAnalyzer::analyze_discards(tile_counts(v.concealed.span()), v.players[0].melds.span(),
                                                  visible_tile_counts(v), v.profile);
    const auto key = [&](const TurnAction &action) {
        const auto t = action.tile.type;
        return std::tuple{is_discard(action) ? a.shanten[t] : 100, is_discard(action) ? -a.ukeire[t] : 0,
                          action.kind != TurnActionKind::RiichiDiscard, action.tile.red, t};
    };
    const auto best = std::min_element(actions.begin(), actions.end(),
                                       [&](const auto &x, const auto &y) { return key(x) < key(y); });
    if (best == actions.end() || !is_discard(*best)) {
        throw std::logic_error("no discard");
    }
    return static_cast<std::size_t>(best - actions.begin());
}

Features turn_features(const SeatObservation &v, std::span<const TurnAction> actions, const SafeTiles &passed,
                       bool search, bool deep) {
    PublicCounts c(v);
    const auto a = HandAnalyzer::analyze_discards(c.hand, v.players[0].melds.span(), c.visible, v.profile);
    int best = 99, outs = 0;
    for (const auto &x : actions) {
        if (!is_discard(x)) {
            continue;
        }
        const auto t = x.tile.type;
        if (a.shanten[t] < best) {
            best = a.shanten[t];
            outs = 0;
        }
        if (a.shanten[t] == best) {
            outs = std::max<int>(outs, a.ukeire[t]);
        }
    }
    if (best == 99) {
        throw std::logic_error("invalid turn analysis");
    }
    const double early = v.live_remaining / 70.0;
    WaitSet universal;
    universal.set();
    for (std::size_t p = 1; p < 4; ++p) {
        if (v.players[p].riichi) {
            universal &= c.river[p] | passed[(p + v.seat) % 4];
        }
    }
    int safe_count = 0;
    for (auto t : v.concealed) {
        safe_count += universal[t.type];
    }
    Features rows;
    rows.reserve(actions.size());
    for (const auto &x : actions) {
        Vector f{};
        if (!is_discard(x)) {
            f[feature("kan")] = x.kind == TurnActionKind::ClosedKan || x.kind == TurnActionKind::AddedKan;
            f[feature("abort")] = x.kind == TurnActionKind::NineTerminals;
            if (f[feature("kan")] != 0) {
                f[feature("kan_threat")] = c.threats;
                f[feature("kan_ready")] = best == 0;
                f[feature("kan_added")] = x.kind == TurnActionKind::AddedKan;
                auto hand = c.hand;
                auto melds = v.players[0].melds;
                if (x.kind == TurnActionKind::ClosedKan) {
                    hand[x.tile.type] = 0;
                    if (!melds.push_back(Meld{MeldKind::Quad, x.tile.type})) {
                        throw std::logic_error("too many kan");
                    }
                } else {
                    --hand[x.tile.type];
                    for (auto &m : melds) {
                        if (m.tile == x.tile.type && m.kind == MeldKind::Triplet) {
                            m.kind = MeldKind::Quad;
                        }
                    }
                }
                f[feature("kan_loss")] = HandAnalyzer::shanten(hand, melds.span(), v.profile) - best;
            } else {
                f[feature("abort_distance")] = best - 3;
            }
        } else {
            const auto t = x.tile.type;
            const int s = a.shanten[t];
            const int u = a.ukeire[t];
            const bool ready = s == 0, riichi = x.kind == TurnActionKind::RiichiDiscard;
            const double fraction = s == best ? (u + 1.0) / (outs + 1.0) : 0;
            const int rank = rank_of(t);
            double connections = 0;
            if (is_suited(t)) {
                for (const int d : {-2, -1, 1, 2}) {
                    if (rank + d >= 1 && rank + d <= 9 && c.hand[static_cast<std::size_t>(t + d)]) {
                        connections += std::abs(d) == 1 ? 0.5 : 0.25;
                    }
                }
            }
            double danger = 0, unsafe = 0, dealer = 0, open = 0;
            double single = 0, triple = 0, expensive = 0, flush = 0, late_risk = 0, ippatsu = 0;
            const double late = 1 - early;
            const double tile_bonus = c.dora[t] + x.tile.red;
            const bool far = best >= 2;
            for (std::size_t p = 1; p < 4; ++p) {
                const auto &other = v.players[p];
                if (other.riichi) {
                    const auto safe = c.river[p] | passed[(v.seat + p) % 4];
                    const auto risk = exposure(t, c.visible, safe);
                    risk_features(f, c, v, t, p, risk, safe, best, late);
                    danger += risk;
                    ippatsu += risk * other.ippatsu_active;
                    unsafe += !safe[t];
                    if (p == v.dealer_relative) {
                        dealer = risk;
                    }
                } else {
                    const double risk = exposure(t, c.visible, c.river[p]);
                    if (c.open_melds[p]) {
                        risk_features(f, c, v, t, p, risk, c.river[p], best, late);
                    }
                    if (other.melds.size() >= 2) {
                        open += risk * late;
                    }
                    if (c.open_melds[p] == 1) {
                        single += risk * late;
                    }
                    if (c.open_melds[p] >= 3) {
                        triple += risk;
                    }
                    if (c.open_melds[p] > 0) {
                        expensive += risk * late * std::min(3, c.open_bonus[p]) / 2;
                        if (c.flush_suit[p] >= 0 && (t / 9 == c.flush_suit[p] || is_honor(t))) {
                            flush += risk;
                        }
                    }
                    late_risk += risk * late * late / 3;
                }
            }
            const auto w = ready ? wait_info(v, c, x.tile, riichi || v.players[0].riichi) : WaitInfo{};
            f[feature("shanten_loss")] = double(s - best);
            f[feature("ukeire_fraction")] = fraction - 1;
            f[feature("ukeire_gap")] = s == best ? (u - outs) / 12.0 : 0;
            f[feature("tenpai")] = double(ready);
            f[feature("dead_wait")] = double(u == 0);
            f[feature("dora")] = double(c.dora[t]);
            f[feature("red")] = double(x.tile.red);
            f[feature("honor")] = double(is_honor(t));
            f[feature("edge")] = double(is_terminal(t));
            f[feature("duplicate")] = double(c.hand[t] - 1);
            f[feature("value_honor")] = double(value_honor(v, t));
            f[feature("connections")] = connections;
            f[feature("visible")] = (c.visible[t] - c.hand[t]) / 3.0;
            f[feature("suited_middle")] = double(rank >= 4 && rank <= 6);
            f[feature("terminal_or_honor")] = double(is_terminal_or_honor(t));
            f[feature("recently_safe")] = double(c.recent[t]);
            f[feature("riichi")] = double(riichi);
            f[feature("riichi_late")] = riichi * (1 - early);
            f[feature("riichi_threat")] = double(riichi && c.threats);
            f[feature("riichi_wait")] = riichi * u / 6.0;
            f[feature("riichi_lead")] = riichi * c.lead;
            f[feature("danger")] = danger;
            f[feature("unsafe")] = unsafe;
            f[feature("danger_far")] = danger * (best >= 2);
            f[feature("danger_one")] = danger * (best == 1);
            f[feature("danger_ready")] = danger * (best == 0);
            f[feature("danger_early")] = danger * early;
            f[feature("danger_lead")] = danger * c.lead;
            f[feature("danger_dora")] = danger * std::min(c.bonus, 3) / 3;
            f[feature("dealer_danger")] = dealer;
            f[feature("open_danger")] = open;
            f[feature("furiten")] = double(w.furiten);
            f[feature("wait_value")] = w.value;
            f[feature("win_outs")] = w.outs / 6;
            f[feature("riichi_yaku")] = riichi * w.yaku;
            const double bonus = std::min(c.bonus, 3) / 3.0;
            f[feature("riichi_dama_value")] = riichi * w.dama;
            f[feature("riichi_dealer")] = riichi && v.dealer_relative == 0;
            f[feature("riichi_furiten")] = riichi && w.furiten;
            f[feature("riichi_low_outs")] = riichi && u <= 3;
            f[feature("riichi_late_lead")] = riichi * late * c.lead;
            f[feature("riichi_dora")] = riichi * bonus;
            f[feature("riichi_good_wait_yaku")] = riichi * (u >= 5) * w.yaku;
            f[feature("riichi_dama_lead")] = riichi * c.lead * w.yaku;
            f[feature("dama_yaku")] = w.yaku;
            f[feature("bad_wait")] = ready && u <= 3;
            f[feature("honor_wait")] = w.honors / 3;
            f[feature("dead_ron")] = ready && w.outs == 0;
            f[feature("tenpai_late")] = ready * late;
            if (is_suited(t)) {
                const bool l = rank > 1 && c.hand[t - 1], r = rank < 9 && c.hand[t + 1];
                f[feature("dora_neighbor")] = (rank > 1 && c.dora[t - 1]) || (rank < 9 && c.dora[t + 1]);
                f[feature("has_run")] =
                    (l && r) || (l && rank > 2 && c.hand[t - 2]) || (r && rank < 8 && c.hand[t + 2]);
                f[feature("double_sided")] = (l && rank >= 3 && rank <= 8) || (r && rank >= 2 && rank <= 7);
                f[feature("off_suit")] =
                    *std::max_element(c.suits.begin(), c.suits.begin() + 3) + c.suits[3] >= 11 &&
                    c.suits[t / 9] <= 3;
            }
            f[feature("lone_honor")] = is_honor(t) && c.hand[t] == 1;
            f[feature("live_value_pair")] = value_honor(v, t) && c.hand[t] == 2 && c.visible[t] < 4;
            f[feature("near_tanyao")] = is_terminal_or_honor(t) && c.edges <= 2;
            f[feature("discard_pair")] = c.hand[t] == 2;
            f[feature("discard_triplet")] = c.hand[t] >= 3;
            f[feature("isolated")] = connections == 0 && c.hand[t] == 1;
            f[feature("keep_shanten_late")] = (s > best) * late;
            f[feature("recent_late")] = c.recent[t] * late;
            f[feature("recent_open")] = c.recent[t] * (open + single);
            f[feature("cut_dora_early")] = tile_bonus * early;
            f[feature("threat_nonready")] = unsafe * (best != 0);
            f[feature("threat_dora")] = danger * tile_bonus;
            f[feature("threat_low_value")] = danger * (c.bonus == 0);
            f[feature("threat_ready_outs")] = danger * ready * u / 6;
            f[feature("threat_ippatsu")] = ippatsu;
            f[feature("threat_dealer_self")] = danger * (v.dealer_relative == 0);
            f[feature("threat_no_outs")] = danger * (outs < 5);
            f[feature("threat_late_lead")] = danger * late * c.lead;
            f[feature("open_one")] = single;
            f[feature("open_three")] = triple;
            f[feature("open_nonready")] = open * (best != 0);
            f[feature("open_lead")] = (open + single) * c.lead;
            f[feature("open_dora")] = expensive;
            f[feature("open_flush")] = flush;
            f[feature("late_exposure")] = late_risk;
            f[feature("late_nonready")] = late_risk * (best != 0);
            f[feature("late_lead")] = late_risk * c.lead;
            f[feature("late_dora")] = late_risk * bonus;
            f[feature("late_far")] = late_risk * far;
            if (search && s == 1 && best == 1 && u > 0 && u * 2 >= outs) {
                next_waits(f, v, c, a, x.tile, deep);
            } else if (deep && best == 2 && s == 2 && u > 0 && u * 4 >= outs * 3) {
                next_waits(f, v, c, a, x.tile, true);
            }
            if (u > 0 && s == best) {
                for (TileType draw = 0; draw < 34; ++draw) {
                    if (!a.improving[t][draw]) {
                        continue;
                    }
                    const auto frequency = (4 - c.visible[draw]) / static_cast<double>(u);
                    f[feature("improving_bonus")] += frequency * c.dora[draw];
                    f[feature("improving_pair")] += frequency * (c.hand[draw] >= 2);
                    f[feature("improving_edge")] += frequency * is_terminal_or_honor(draw);
                    f[feature("improving_furiten")] += frequency * c.river[0][draw];
                }
            }
            f[feature("weaker_shape_live")] = s > best ? std::min(1., u / 25.) : 0;
            f[feature("depleted_pair")] = c.hand[t] == 2 && c.visible[t] == 4;
            f[feature("value_honor_dead")] = value_honor(v, t) && c.visible[t] >= 3;
            f[feature("value_honor_early")] = value_honor(v, t) * early;
            f[feature("dama_wide")] = w.dama * (u >= 5);
            f[feature("riichi_bad_dama")] = riichi * w.dama * (u <= 3);
            f[feature("riichi_cheap_dama")] = riichi && w.yaku > 0 && w.dama < 0.4;
            f[feature("riichi_late_no_yaku")] = riichi * late * (w.yaku == 0);
            f[feature("threat_cheap_ready")] = danger * ready * (w.value < 0.4);
            f[feature("threat_bad_wait")] = danger * ready * (u <= 3);
            f[feature("threat_push")] = danger * ready * w.value;
            f[feature("threat_tenpai_lead")] = danger * ready * c.lead;
            f[feature("late_safe")] = late * (late_risk == 0);
            f[feature("late_valuable")] = late * ready * w.value;
            f[feature("open_tenpai")] = (open + single) * ready;
            f[feature("open_far")] = (open + single) * far;
            f[feature("open_recent")] = (open + single) * c.recent[t] * late;
            f[feature("open_early")] = (open + single) * early;
            f[feature("late_live_honor")] = late * (is_honor(t) && c.visible[t] == 1);
            f[feature("late_double")] = late * (c.hand[t] == 2);
            f[feature("late_last_copy")] = late * (c.visible[t] == 4);
            if (v.dealer_relative != 0) {
                f[feature("late_danger_dealer")] =
                    late * late * exposure(t, c.visible, c.river[v.dealer_relative]);
            }
            const bool south = v.round_wind != kEast;
            f[feature("lead_last_round")] = south * c.lead * late_risk;
            f[feature("reach_last_round")] = south && riichi;
            f[feature("reach_last_round_lead")] = south * riichi * c.lead;
            f[feature("danger_last_round")] = south * danger * c.lead;
            f[feature("discard_dora_trailing")] = south * tile_bonus * c.lead;
            if (c.threats) {
                f[feature("ready_only_safe")] = universal[t] && safe_count == 1;
                f[feature("ready_multiple_safe")] = universal[t] && safe_count >= 3;
                f[feature("fold_progress")] = s == best;
                f[feature("fold_loss")] = s - best;
                f[feature("fold_ukeire")] = fraction - 1;
                f[feature("fold_cheap")] = (s == best && c.bonus == 0);
                f[feature("fold_pair")] = universal[t] && c.hand[t] >= 2;
                f[feature("fold_keep_bonus")] = tile_bonus;
            }
            if (c.last) {
                f[feature("last_dama")] = w.yaku;
                f[feature("last_riichi")] = riichi;
                f[feature("last_ready")] = ready;
                f[feature("last_value")] = w.value;
                f[feature("last_dora")] = tile_bonus * c.lead;
                f[feature("last_close")] = c.close * riichi;
                f[feature("protect_lead")] = (c.position == 1) * riichi;
                f[feature("chase_leader")] = (c.position == 4) * riichi;
            }
            f[feature("last_turn_progress")] = (v.live_remaining < 8 && best == s);
            f[feature("last_turn_ready")] = (v.live_remaining < 8 && ready);
            f[feature("early_value")] = value_honor(v, t) && c.visible[t] == 1 && early > .6;
            f[feature("tanyao_cut")] = is_terminal_or_honor(t) && c.edges == 1;
            f[feature("early_orphan")] = early * (connections == 0 && c.hand[t] == 1);
            f[feature("near_dora")] =
                is_suited(t) && ((rank > 2 && c.dora[t - 2]) || (rank < 8 && c.dora[t + 2]));
            f[feature("overlap")] = connections * (c.hand[t] >= 2);
            f[feature("reserve_safe")] = early * is_honor(t) * (c.visible[t] >= 3);
            f[feature("pair_only")] = c.pairs == 1 && c.hand[t] == 2;
            f[feature("pair_excess")] = c.pairs >= 3 && c.hand[t] == 2;
            f[feature("cut_weak")] = s > best && outs < 4;
            f[feature("can_flush")] = is_suited(t) && c.suits[t / 9] >= 9;
            f[feature("chiitoi")] = c.pairs >= 5 && c.hand[t] == 2;
        }
        rows.push_back(f);
    }
    return rows;
}

Features reaction_features(const SeatObservation &v, std::span<const Reaction> actions) {
    PublicCounts c(v);
    const auto &self = v.players[0];
    const int before = HandAnalyzer::shanten(c.hand, self.melds.span(), v.profile);
    const auto tile = v.pending_tile.value();
    const auto t = tile.type;
    Features rows;
    rows.reserve(actions.size());
    for (const auto &x : actions) {
        Vector f{};
        if (x.kind != ReactionKind::Pass) {
            const bool chi = x.kind == ReactionKind::Chi, kan = x.kind == ReactionKind::OpenKan;
            auto hand = c.hand;
            auto melds = self.melds;
            WaitSet forbidden;
            forbidden.set(t);
            if (chi) {
                const auto start = x.chi_start;
                for (TileType i = start; i < start + 3; ++i) {
                    if (i != t) {
                        --hand[i];
                    }
                }
                if (t == start + 2 && rank_of(start) > 1) {
                    forbidden.set(start - 1);
                }
                if (t == start && rank_of(start) < 7) {
                    forbidden.set(start + 3);
                }
            } else {
                hand[t] = static_cast<std::uint8_t>(hand[t] - (kan ? 3 : 2));
            }
            const auto kind = chi ? MeldKind::Sequence : kan ? MeldKind::Quad : MeldKind::Triplet;
            if (!melds.push_back(Meld{kind, chi ? x.chi_start : t, true})) {
                throw std::logic_error("meld overflow");
            }
            bool yakuhai = false, simple_melds = true;
            for (const auto &m : melds) {
                yakuhai |= m.kind != MeldKind::Sequence && value_honor(v, m.tile);
                simple_melds &= is_simple(m.tile) && !(m.kind == MeldKind::Sequence && rank_of(m.tile) == 7);
            }
            int edges = 0;
            for (TileType i = 0; i < 34; ++i) {
                if (is_terminal_or_honor(i)) {
                    edges += hand[i];
                }
            }
            int after = 99, u = 0;
            bool tanyao = false;
            if (kan) {
                after = HandAnalyzer::shanten(hand, melds.span(), v.profile);
                tanyao = simple_melds && edges == 0;
            } else {
                const auto a = HandAnalyzer::analyze_discards(hand, melds.span(), c.visible, v.profile);
                for (TileType i = 0; i < 34; ++i) {
                    if (!hand[i] || forbidden[i]) {
                        continue;
                    }
                    if (a.shanten[i] < after) {
                        after = a.shanten[i];
                        u = 0;
                        tanyao = false;
                    }
                    if (a.shanten[i] == after) {
                        u = std::max<int>(u, a.ukeire[i]);
                        tanyao |= simple_melds && edges == is_terminal_or_honor(i);
                    }
                }
            }
            if (after == 99 || before == 99) {
                throw std::logic_error("invalid call analysis");
            }
            f[feature("call")] = 1;
            f[feature("pon")] = x.kind == ReactionKind::Pon;
            f[feature("open_kan")] = kan;
            f[feature("call_gain")] = before - after;
            f[feature("call_ready")] = after == 0;
            f[feature("call_yakuhai")] = !chi && value_honor(v, t);
            f[feature("call_tanyao")] = tanyao;
            f[feature("call_other_yaku")] = yakuhai && f[feature("call_yakuhai")] == 0;
            f[feature("call_open")] = !hand_is_closed(self.melds.span());
            f[feature("call_dora")] = c.dora[t] + tile.red;
            f[feature("call_late")] = 1 - v.live_remaining / 70.0;
            f[feature("call_threat")] = c.threats > 0;
            f[feature("call_bad_shape")] = !kan && u < 5;
            f[feature("call_no_yaku")] = !yakuhai && !tanyao;
            f[feature("call_valuable")] = std::min(c.bonus, 3) / 3.0;
            f[feature("call_tanyao_yaku")] = tanyao && yakuhai;
            f[feature("call_marginal_tanyao")] = simple_melds && edges <= 2 && !tanyao;
            f[feature("call_open_gain")] = (before - after) * f[feature("call_open")];
            f[feature("call_tenpai_yaku")] = after == 0 && (yakuhai || tanyao);
            f[feature("call_late_ready")] = (after == 0) * f[feature("call_late")];
            f[feature("call_tenpai_value")] = (after == 0) * f[feature("call_valuable")];
            f[feature("call_dealer")] = v.dealer_relative == 0;
            f[feature("call_lead")] = c.lead;
            f[feature("call_threat_ready")] = after == 0 && c.threats;
            f[feature("call_no_gain")] = before <= after;
            f[feature("call_first")] = self.melds.empty() && before >= 2;
            f[feature("call_flush")] = is_suited(t) && c.suits[t / 9] + c.suits[3] >= 11;
            f[feature("call_yaku_gain")] = (before - after) * (yakuhai || tanyao);
            f[feature("call_chi_bad_wait")] = chi && u < 5;
            f[feature("call_tenpai_outs")] = after == 0 ? u / 6. : 0;
            f[feature("call_kan_yaku")] = kan && yakuhai;
            f[feature("call_far")] = after >= 2;
            f[feature("call_cheap")] = c.bonus == 0 && !c.dora[t] && !tile.red;
            f[feature("call_slow")] = after == 1 && u < 9;
            f[feature("call_last_round")] = v.round_wind != kEast;
            f[feature("call_last_round_lead")] = (v.round_wind != kEast) * c.lead;
            if (c.last) {
                f[feature("last_call")] = 1;
                f[feature("last_call_ready")] = after == 0;
                f[feature("last_call_lead")] = c.position == 1;
                f[feature("last_call_cheap")] = c.bonus == 0;
                f[feature("last_call_trailing")] = c.position == 4;
            }
            f[feature("call_closed_threat")] = c.threats && self.melds.empty();
            f[feature("call_shanten_one")] = after == 1;
            f[feature("call_valuable_early")] = (c.bonus >= 2 && v.live_remaining > 35);
            f[feature("call_dead_wait")] = u == 0 && !kan;
            f[feature("call_many_melds")] = self.melds.size() >= 2;
            f[feature("call_cheap_tanyao")] = c.bonus == 0 && tanyao;
            f[feature("call_slow_pon")] = !chi && after >= 2;
            f[feature("call_honor_early")] = is_honor(t) && v.live_remaining > 35;
        }
        rows.push_back(f);
    }
    return rows;
}

std::size_t greedy(const Features &rows, const Vector &weights) {
    if (rows.empty()) {
        throw std::logic_error("empty choices");
    }
    std::size_t best = 0;
    double peak = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto score = std::inner_product(rows[i].begin(), rows[i].end(), weights.begin(), 0.0);
        if (score > peak) {
            peak = score;
            best = i;
        }
    }
    return best;
}

} // namespace riichi::linear
