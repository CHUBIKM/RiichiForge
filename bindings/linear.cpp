// Native on-policy self-play. The actor is in linear_policy.cpp and cannot
// inspect the match engine. Only trajectories and settlements enter learning.
#include "riichi/linear_policy.hpp"
#include "riichi/match.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <numeric>
#include <thread>

#include "public_linear.hpp"

namespace py = pybind11;

namespace {
using namespace riichi;
using namespace riichi::linear;
constexpr int dim = names.size();

std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
constexpr std::uint64_t stride = 0x9e3779b97f4a7c15ULL;

struct Trace {
    Vector score{};
    double value = 0;
    double advantage = 0;
};
struct Record {
    int rank = 0, points = 0, wins = 0, losses = 0, calls = 0, reaches = 0;
};
struct Result {
    std::array<Record, 4> records{};
    std::vector<std::array<Trace, 4>> hands;
    int decisions = 0, frozen_decisions = 0, completed = 0;
    double entropy = 0;
};

std::size_t sample(const Features &rows, const Vector &w, std::uint64_t &rng, Trace &trace, double &entropy) {
    std::array<double, TurnActionList::capacity()> p{};
    const auto n = rows.size();
    if (n == 0 || n > p.size()) {
        throw std::logic_error("invalid choices");
    }
    for (std::size_t i = 0; i < n; ++i) {
        p[i] = std::inner_product(w.begin(), w.end(), rows[i].begin(), 0.0);
    }
    const double top = *std::max_element(p.begin(), p.begin() + n);
    double total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total += p[i] = std::exp(p[i] - top);
    }
    rng += stride;
    double u = static_cast<double>(mix(rng) >> 11) * 0x1.0p-53 * total;
    std::size_t chosen = 0;
    while (chosen + 1 < n && u >= p[chosen]) {
        u -= p[chosen++];
    }
    // Gradient of log pi(a|s) for a linear softmax.
    for (std::size_t i = 0; i < n; ++i) {
        const auto prob = p[i] / total;
        if (prob > 0) {
            entropy -= prob * std::log(prob);
        }
        const double scale = (i == chosen) - prob;
        for (int j = 0; j < dim; ++j) {
            trace.score[j] += scale * rows[i][j];
        }
    }
    return chosen;
}

Result play(std::uint64_t seed, std::uint64_t rng, int hero, const Vector &w,
            const std::optional<Vector> &opponent, double lambda, const std::vector<Vector> &snapshots,
            bool search, bool deep) {
    const bool train = hero < 0;
    // Half the tables use the current policy in all seats. On the rest,
    // alternate two current seats with two greedy frozen historical actors.
    // Participation is independent of draws and action RNG consumption.
    std::array<const Vector *, 4> history{};
    const auto assignment = mix(rng ^ 0x49ce03abf09db68bULL);
    if (train && !snapshots.empty() && (assignment & 1)) {
        const auto offset = (assignment >> 1) & 1;
        history[offset] = &snapshots[(assignment >> 2) % snapshots.size()];
        history[offset + 2] = &snapshots[mix(assignment) % snapshots.size()];
    }
    Match match{RuleProfile::mahjong_soul_four_player()};
    match.reset(seed);
    auto &game = match.game();
    Result result;
    if (train) {
        result.hands.reserve(16);
    }
    int completed = 0;
    while (!match.finished()) {
        if (completed == 256) {
            throw std::runtime_error("hand limit");
        }
        if (train) {
            result.hands.emplace_back();
        }
        SafeTiles safe{};
        if (train) {
            // Public approximation to expected terminal placement at hand
            // boundaries, used only as a control variate / TD bootstrap.
            const double scale =
                5000 * std::sqrt(std::max(1, 8 - 4 * match.round_index() - match.hand_index()));
            for (int s = 0; s < 4; ++s) {
                for (int other = 0; other < 4; ++other) {
                    result.hands.back()[s].value +=
                        std::tanh((game.player(s).points - game.player(other).points) / scale) / 3;
                }
            }
        }
        const auto decide = [&](int s, const Features &rows) {
            if (history[s]) {
                ++result.frozen_decisions;
                return greedy(rows, *history[s]);
            }
            ++result.decisions;
            if (train) {
                return sample(rows, w, rng, result.hands.back()[s], result.entropy);
            }
            return greedy(rows, s == hero ? w : opponent.value());
        };
        for (int steps = 0; game.phase() != Phase::Finished; ++steps) {
            if (steps >= 512) {
                throw std::runtime_error("transition limit");
            }
            if (game.phase() == Phase::Discard) {
                const auto s = game.current_player();
                const auto actions = game.legal_turn_actions();
                if (actions.empty()) {
                    throw std::runtime_error("no turn");
                }
                std::size_t i = 0;
                if (actions.size() > 1 && actions[0].kind != TurnActionKind::Tsumo) {
                    const auto v = observe_seat(game, s);
                    i = !train && hero != s && !opponent
                            ? baseline(v, actions.span())
                            : decide(s, turn_features(v, actions.span(), safe, search, deep));
                }
                if (!game.apply_turn_action(s, actions[i])) {
                    throw std::runtime_error("illegal turn");
                }
                continue;
            }
            FixedVector<Reaction, 4> selected;
            for (std::uint8_t s = 0; s < 4; ++s) {
                const auto actions = game.legal_reactions(s);
                if (actions.empty()) {
                    continue;
                }
                std::size_t i = 0;
                if (actions.size() > 1) {
                    if (actions[1].kind == ReactionKind::Ron) {
                        i = 1;
                    } else if (train || hero == s || opponent) {
                        i = decide(s, reaction_features(observe_seat(game, s), actions.span()));
                    }
                }
                if (!selected.push_back(actions[i])) {
                    throw std::runtime_error("reaction overflow");
                }
            }
            if (game.pending_kind() == PendingKind::Discard) {
                for (int s = 0; s < 4; ++s) {
                    if (game.player(s).riichi) {
                        safe[s].set(game.pending_tile()->type);
                    }
                }
            }
            if (!game.resolve_reactions(selected.span())) {
                throw std::runtime_error("illegal reaction");
            }
        }
        for (std::uint8_t s = 0; s < 4; ++s) {
            auto &record = result.records[s];
            record.reaches += game.player(s).riichi;
            record.calls += !hand_is_closed(game.player(s).melds.span());
            record.losses += game.result().loser == s;
            for (auto winner : game.result().winners) {
                record.wins += winner == s;
            }
        }
        ++completed;
        if (!match.advance(mix(seed + stride * completed))) {
            throw std::runtime_error("advance failed");
        }
    }
    result.completed = completed;
    const auto &end = match.settlement();
    if (!end.valid || std::accumulate(end.raw_points.begin(), end.raw_points.end(), 0) != 100000) {
        throw std::runtime_error("invalid settlement");
    }
    for (int s = 0; s < 4; ++s) {
        result.records[s].rank = end.placements[s] + 1;
        result.records[s].points = end.raw_points[s];
        if (!train) {
            continue;
        }
        double next = 1 - 2.0 * end.placements[s] / 3, tail = 0;
        for (auto it = result.hands.rbegin(); it != result.hands.rend(); ++it) {
            auto &trace = (*it)[s];
            tail = next - trace.value + lambda * tail;
            trace.advantage = tail;
            next = trace.value;
        }
    }
    return result;
}

void validate(const Vector &weights) {
    for (auto w : weights) {
        if (!std::isfinite(w) || std::abs(w) > 1000) {
            throw std::invalid_argument("invalid weight");
        }
    }
}

py::dict batch(const std::vector<std::uint64_t> &seeds, const Vector &weights, int threads, bool train,
               double lambda, std::optional<Vector> opponent, std::uint64_t action_seed,
               const std::vector<Vector> &snapshots, bool search, bool deep) {
    if (threads < 1 || threads > 128 || seeds.empty() || !(lambda >= 0 && lambda <= 1) ||
        (train && opponent) || (!train && !snapshots.empty())) {
        throw std::invalid_argument("invalid batch");
    }
    validate(weights);
    if (opponent) {
        validate(*opponent);
    }
    for (const auto &w : snapshots) {
        validate(w);
    }
    deep = deep || has_deep_weights(weights) || (opponent && has_deep_weights(*opponent)) ||
           std::any_of(snapshots.begin(), snapshots.end(), has_deep_weights);
    if (deep && !search) {
        throw std::invalid_argument("deep features require search");
    }
    if (!search) {
        const auto requires_search = [](const auto &w) {
            return std::any_of(w.begin() + feature("next_outs"), w.begin() + feature("next_outs_early") + 1,
                               [](double x) { return x != 0; });
        };
        if (requires_search(weights) || (opponent && requires_search(*opponent)) ||
            std::any_of(snapshots.begin(), snapshots.end(), requires_search)) {
            throw std::invalid_argument("cannot disable required lookahead");
        }
    }
    const std::size_t n = seeds.size() * (train ? 1 : 4);
    std::vector<Result> results(n);
    {
        py::gil_scoped_release unlock;
        std::atomic_size_t next{0};
        std::exception_ptr failure;
        std::mutex lock;
        const auto worker = [&] {
            try {
                for (auto i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
                    const auto seed = seeds[train ? i : i / 4];
                    results[i] = play(seed, mix(seed ^ action_seed), train ? -1 : static_cast<int>(i % 4),
                                      weights, opponent, lambda, snapshots, search, deep);
                }
            } catch (...) {
                std::lock_guard guard(lock);
                failure = std::current_exception();
                next.store(n);
            }
        };
        {
            std::vector<std::jthread> pool;
            for (std::size_t i = 0; i < std::min<std::size_t>(threads, n); ++i) {
                pool.emplace_back(worker);
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
    }
    int hands = 0;
    std::int64_t decisions = 0, frozen_decisions = 0;
    double entropy = 0;
    for (auto &r : results) {
        hands += static_cast<int>(r.hands.size());
        decisions += r.decisions;
        frozen_decisions += r.frozen_decisions;
        entropy += r.entropy;
    }
    py::array_t<int> records({static_cast<int>(n), 4, 7});
    py::array_t<double> traces({train ? hands * 4 : 0, dim + 1});
    auto *data = records.mutable_data();
    auto *trace = traces.mutable_data();
    for (auto &result : results) {
        for (auto &r : result.records) {
            for (int item : {r.rank, r.points, r.wins, r.losses, r.calls, r.reaches, result.completed}) {
                *data++ = item;
            }
        }
        if (train) {
            for (const auto &hand : result.hands) {
                for (const auto &t : hand) {
                    trace = std::copy(t.score.begin(), t.score.end(), trace);
                    *trace++ = t.advantage;
                }
            }
        }
    }
    py::dict out;
    out["records"] = records;
    out["traces"] = traces;
    out["decisions"] = decisions;
    out["frozen_decisions"] = frozen_decisions;
    out["entropy"] = entropy / std::max<std::int64_t>(decisions, 1);
    return out;
}
} // namespace

PYBIND11_MODULE(mahjong_linear, m) {
    m.def("_sample_score",
          [](const std::vector<Vector> &features, const Vector &weights, std::uint64_t seed) {
              validate(weights);
              if (features.empty() || features.size() > TurnActionList::capacity()) {
                  throw py::value_error("invalid candidate count");
              }
              for (const auto &row : features) {
                  validate(row);
              }
              Trace trace;
              double entropy = 0;
              const auto index = sample(features, weights, seed, trace, entropy);
              return py::make_tuple(index, trace.score, entropy);
          });
    m.def("choose_public",
          [](const py::dict &view, const std::vector<std::pair<int, int>> &choices, const Vector &weights) {
              validate(weights);
              return public_linear::choose(view, choices, weights);
          });
    m.def(
        "choose",
        [](const Game &game, std::uint8_t seat, const Vector &weights,
           const std::array<std::uint64_t, 4> &passed) {
            validate(weights);
            const auto view = observe_seat(game, seat);
            if (view.profile.player_count != 4) {
                throw py::value_error("four-player only");
            }
            if (view.phase == Phase::Discard && view.current_relative == 0) {
                auto actions = game.legal_turn_actions();
                if (actions.empty()) {
                    throw py::value_error("no legal actions");
                }
                if (actions.size() == 1 || actions[0].kind == TurnActionKind::Tsumo) {
                    return std::size_t{0};
                }
                SafeTiles safe{};
                for (int i = 0; i < 4; ++i) {
                    safe[i] = WaitSet(passed[i]);
                }
                return greedy(turn_features(view, actions.span(), safe, true, has_deep_weights(weights)),
                              weights);
            }
            auto actions = game.legal_reactions(seat);
            if (actions.empty()) {
                throw py::value_error("no legal actions");
            }
            if (actions.size() == 1) {
                return std::size_t{0};
            }
            if (actions[1].kind == ReactionKind::Ron) {
                return std::size_t{1};
            }
            return greedy(reaction_features(view, actions.span()), weights);
        },
        py::arg("game"), py::arg("seat"), py::arg("weights"),
        py::arg("passed") = std::array<std::uint64_t, 4>{});
    m.attr("features") = py::cast(names);
    m.def("batch", &batch, py::arg("seeds"), py::arg("weights"), py::arg("threads") = 1,
          py::arg("train") = false, py::arg("gae_lambda") = 1.0, py::arg("opponent") = py::none(),
          py::arg("action_seed") = 0x5bd1e995ULL, py::arg("snapshots") = std::vector<Vector>{},
          py::arg("search") = true, py::arg("deep") = false);
}
