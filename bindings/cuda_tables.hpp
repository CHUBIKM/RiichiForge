#pragma once

// Batched host producer for CUDA PPO. Turns and simultaneous reactions have
// the same policy boundaries as MatchEnv. Never pass Game or a hidden state
// to the GPU; only emit public observations, candidate rows and metadata.
#include <array>
#include <bit>
#include <cstring>
#include <exception>
#include <limits>
#include <deque>
#include <optional>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "riichi/policy_frame.hpp"
#include "riichi/match.hpp"

namespace cuda_tables {
using namespace riichi;
namespace py = pybind11;

class Table {
    Match match{RuleProfile::mahjong_soul_four_player()};
    std::uint64_t root;
    std::uint8_t dealer;
    int limit, transitions = 0, step = 0, forced = 0;
    std::uint8_t seat = 0, next_responder = 0;
    TurnActionList turns;
    ReactionList legal;
    FixedVector<Reaction, 4> replies;
    struct Completed {
        HandResult result;
        int round, hand, dealer, honba, sticks;
        std::array<int, 4> points;
        std::array<bool, 4> riichi;
        py::dict as_dict() const {
            py::dict h;
            h["round_index"] = round;
            h["hand_index"] = hand;
            h["reason"] = py::str(py::cast(result.reason));
            h["point_deltas"] = result.point_deltas;
            h["winners"] = std::vector<std::uint8_t>(result.winners.begin(), result.winners.end());
            h["loser"] = result.loser;
            h["win_han"] = result.win_han;
            h["win_yakuman"] = result.win_yakuman;
            h["riichi"] = riichi;
            h["points"] = points;
            h["dealer_continues"] = result.dealer_continues;
            h["dealer"] = dealer;
            h["honba"] = honba;
            h["riichi_sticks"] = sticks;
            return h;
        }
    };
    std::vector<Completed> hands;

    void transition() {
        ++transitions;
        if (++step > 512)
            throw std::runtime_error("transition limit exceeded");
    }
    void reply(const Reaction &r) {
        if (!replies.push_back(r))
            throw std::logic_error("too many responses");
    }
    void finish_hand() {
        const auto &g = match.game();
        auto &h = hands.emplace_back();
        h.result = g.result();
        h.round = match.round_index();
        h.hand = match.hand_index();
        h.dealer = g.dealer();
        h.honba = g.honba();
        h.sticks = g.riichi_sticks();
        for (std::uint8_t s = 0; s < 4; ++s) {
            h.riichi[s] = g.player(s).riichi;
            h.points[s] = g.player(s).points;
        }
        if (!match.advance(hand_seed(root, hands.size())))
            throw std::runtime_error("match advance failed");
        if (!match.finished() && hands.size() >= static_cast<std::size_t>(limit))
            throw std::runtime_error("hand limit exceeded");
        step = 0;
    }

  public:
    std::int64_t job;
    int decisions = 0;
    Table(std::int64_t id, std::uint64_t seed, std::uint8_t initial, int max_hands)
        : root(seed), dealer(initial), limit(max_hands), job(id) {
        if (dealer >= 4 || limit < 1)
            throw std::invalid_argument("invalid initial seat or hand limit");
        match.reset(seed, initial);
    }
    bool advance() {
        auto &g = match.game();
        while (!match.finished()) {
            if (g.phase() == Phase::Finished) {
                finish_hand();
                continue;
            }
            if (g.phase() == Phase::Discard) {
                seat = g.current_player();
                turns = g.legal_turn_actions();
                if (turns.empty())
                    throw std::logic_error("no legal turn");
                if (turns.size() > 1 && turns[0].kind != TurnActionKind::Tsumo)
                    return true;
                if (!g.apply_turn_action(seat, turns[0]))
                    throw std::logic_error("forced turn rejected");
                ++forced;
                transition();
                continue;
            }
            while (next_responder < 4) {
                seat = next_responder++;
                legal = g.legal_reactions(seat);
                if (legal.empty())
                    continue;
                const bool ron = legal.size() > 1 && legal[1].kind == ReactionKind::Ron;
                if (!ron && legal.size() > 1)
                    return true;
                reply(legal[ron ? 1 : 0]);
                ++forced;
            }
            if (!g.resolve_reactions(replies.span()))
                throw std::logic_error("response rejected");
            next_responder = 0;
            replies.clear();
            transition();
        }
        return false;
    }
    void choose(std::size_t index) {
        auto &g = match.game();
        if (g.phase() == Phase::Discard) {
            if (index >= turns.size() || !g.apply_turn_action(seat, turns[index]))
                throw std::invalid_argument("invalid turn index");
            transition();
        } else {
            if (index >= legal.size())
                throw std::invalid_argument("invalid reaction index");
            reply(legal[index]);
        }
        ++decisions;
    }
    std::array<float, 16> public_context(const SeatObservation &v) const {
        return frame_context(match,v,dealer,seat);
    }
    void pack(std::uint32_t *f, std::uint64_t seed, std::int64_t first_job) const {
        pack_frame(f, seed, first_job, match, dealer, seat, turns, legal, job, decisions, hands.size());
    }
    int encode(float *obs, float *context, float *candidates, std::int64_t *meta) const {
        const auto v = observe_seat(match.game(), seat);
        const bool turn = v.phase == Phase::Discard;
        std::array<float, kObservationSize> matrix;
        encode_observation(v, matrix, false);
        for (std::size_t t = 0; t < 34; ++t) {
            for (std::size_t ch = 0; ch < 64; ++ch)
                obs[ch * 34 + t] = matrix[t * 64 + ch];
        }
        if (turn) {
            const auto hand = tile_counts(v.concealed.span());
            const auto visible = visible_tile_counts(v);
            for (std::size_t t = 0; t < 34; ++t) {
                obs[48 * 34 + t] = hand[t];
                obs[49 * 34 + t] = visible[t];
            }
        }
        const auto ctx = public_context(v);
        std::copy(ctx.begin(), ctx.end(), context);
        const auto n = turn ? turns.size() : legal.size();
        std::fill_n(candidates, 48 * 47, 0.f);
        for (std::size_t i = 0; i < n; ++i) {
            auto *f = candidates + i * 47;
            const int kind = turn ? int(turns[i].kind) : 7 + int(legal[i].kind);
            auto tile = turn ? turns[i].tile : v.pending_tile.value();
            if (!turn && legal[i].kind == ReactionKind::Chi)
                tile.type = legal[i].chi_start;
            f[kind] = 1;
            if (tile.type < 34)
                f[12 + tile.type] = 1;
            f[46] = tile.red;
        }
        meta[0] = job;
        meta[1] = seat;
        meta[2] = decisions;
        meta[3] = static_cast<std::int64_t>(hands.size());
        meta[4] = static_cast<std::int64_t>(n);
        return static_cast<int>(n);
    }
    py::dict summary() const {
        const auto &s = match.settlement();
        if (!s.valid || !match.finished())
            throw std::logic_error("invalid settlement");
        py::dict out, settlement;
        settlement["oka"] = s.oka;
        settlement["raw_points"] = s.raw_points;
        settlement["placements"] = s.placements;
        settlement["score_tenths"] = s.score_tenths;
        out["settlement"] = settlement;
        py::list results;
        for (const auto &h : hands)
            results.append(h.as_dict());
        out["hand_results"] = results;
        out["hands"] = hands.size();
        out["player_count"] = 4;
        out["seed"] = root;
        out["initial_dealer"] = dealer;
        out["transitions"] = transitions;
        out["forced_actions"] = forced;
        return out;
    }
};

// Respect the original worker/local-slot order, including insertion into
// vacated slots on the next tick, so RNG streams and batches compare exactly.
inline py::dict collect(const py::list &jobs, int workers, int slots, int limit, const py::function &infer) {
    if (workers < 1 || slots < 1 || workers > 4096 || slots > 4096 || workers * slots > 4096)
        throw std::invalid_argument("invalid table capacity");
    const int capacity = workers * slots;
    std::vector<std::optional<Table>> tables(capacity);
    std::vector<std::deque<int>> free(workers);
    for (int i = 0; i < capacity; ++i)
        free[i / slots].push_back(i);
    py::array_t<float> obs({capacity, 64, 34}), context({capacity, 16}), candidates({capacity, 48, 47});
    py::array_t<std::int64_t> meta({capacity, 5});
    auto *obs_ptr = obs.mutable_data();
    auto *ctx_ptr = context.mutable_data();
    auto *cand_ptr = candidates.mutable_data();
    auto *meta_ptr = meta.mutable_data();
    py::dict results;
    std::size_t assigned = 0, completed = 0;
    std::vector<int> indices;
    indices.reserve(capacity);
    while (completed < jobs.size()) {
        for (auto &queue : free) {
            while (!queue.empty() && assigned < jobs.size()) {
                const int i = queue.front();
                queue.pop_front();
                const auto job = jobs[assigned++].cast<py::dict>();
                tables[i].emplace(job["job_id"].cast<std::int64_t>(), job["seed"].cast<std::uint64_t>(),
                                  job["dealer"].cast<std::uint8_t>(), limit);
            }
        }
        indices.clear();
        int width = 0;
        for (int i = 0; i < capacity; ++i) {
            if (!tables[i])
                continue;
            auto &table = *tables[i];
            if (!table.advance()) {
                results[py::int_(table.job)] = table.summary();
                tables[i].reset();
                free[i / slots].push_back(i);
                ++completed;
                continue;
            }
            const auto row = indices.size();
            width = std::max(width, table.encode(obs_ptr + row * 64 * 34, ctx_ptr + row * 16,
                                                 cand_ptr + row * 48 * 47, meta_ptr + row * 5));
            indices.push_back(i);
        }
        if (indices.empty())
            continue;
        auto selected =
            infer(indices.size(), width, obs, context, candidates, meta).cast<std::vector<std::size_t>>();
        if (selected.size() != indices.size())
            throw std::runtime_error("wrong action count");
        for (std::size_t i = 0; i < indices.size(); ++i)
            tables[indices[i]]->choose(selected[i]);
    }
    return results;
}

// A single compact row per active table is sufficient for both inference
// and replay. Parallel work never touches Python, and the compaction barrier
// preserves the original slot ordering and the deterministic job streams.
inline py::dict collect_packed(const py::list &jobs, int workers, int slots, int limit, int threads,
                               std::uint64_t seed, py::array_t<std::int32_t, py::array::c_style> frame,
                               const py::function &infer, int chunks) {
    if (workers < 1 || slots < 1 || workers > 4096 || slots > 4096 || workers * slots > 4096 || threads < 1 ||
        threads > 128 || jobs.empty())
        throw std::invalid_argument("invalid table configuration");
#ifndef _OPENMP
    if (threads > 1)
        throw std::invalid_argument("build mahjong_core with OpenMP or request a single thread");
#endif
    const int capacity = workers * slots;
    const auto *storage = frame.data();
    const auto check_frame = [&] {
        if (frame.ndim() != 2 || frame.shape(0) != capacity || frame.shape(1) != 96 ||
            !frame.writeable() || !(frame.flags() & py::array::c_style) || frame.data() != storage ||
            !frame.dtype().is(py::dtype::of<std::int32_t>()) ||
            reinterpret_cast<std::uintptr_t>(storage) % alignof(std::uint32_t))
            throw std::invalid_argument("need stable aligned writable contiguous int32[capacity,96]");
    };
    check_frame();
    const auto first = jobs[0].cast<py::dict>()["job_id"].cast<std::int64_t>();
    if (first < 0 || jobs.size() > std::numeric_limits<std::uint32_t>::max() ||
        first > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(jobs.size()))
        throw std::invalid_argument("out of range job id");
    std::vector<std::optional<Table>> tables(capacity);
    std::vector<std::deque<int>> free(workers);
    if (chunks < 1 || chunks > 16 || chunks > capacity)
        throw std::invalid_argument("invalid pipeline size");
    std::vector<int> chosen(capacity, -1);
    std::vector<std::vector<int>> outstanding(chunks);
    std::vector<py::object> pending(chunks);
    std::vector<int> legal_sizes(capacity);
    std::vector<unsigned char> has_action(capacity);
    std::vector<std::exception_ptr> errors(capacity);
    for (int i = 0; i < capacity; ++i)
        free[i / slots].push_back(i);
    std::size_t assigned = 0, completed = 0;
    py::dict results;
    while (completed < jobs.size()) {
        for (auto &queue : free) {
            while (!queue.empty() && assigned < jobs.size()) {
                const int i = queue.front();
                queue.pop_front();
                const auto job = jobs[assigned].cast<py::dict>();
                const auto jid = job["job_id"].cast<std::int64_t>();
                if (jid != first + static_cast<std::int64_t>(assigned))
                    throw std::invalid_argument("expected sequential jobs");
                tables[i].emplace(jid, job["seed"].cast<std::uint64_t>(), job["dealer"].cast<std::uint8_t>(),
                                  limit);
                chosen[i] = -1;
                ++assigned;
            }
        }
        // Advance disjoint table groups in order. Resolve only the event
        // about to be consumed, letting other GPU batches run concurrently.
        for (int part = 0; part < chunks; ++part) {
            const int begin = capacity * part / chunks;
            const int end = capacity * (part + 1) / chunks;
            auto &indices = outstanding[part];
            if (!indices.empty()) {
                const auto result = chunks == 1 ? pending[part] : pending[part]();
                const auto accept = [&](const auto *values, std::size_t n) {
                    if (n != indices.size())
                        throw std::runtime_error("wrong action count");
                    for (std::size_t j = 0; j < n; ++j) {
                        if (values[j] < 0 || values[j] >= legal_sizes[indices[j]])
                            throw std::invalid_argument("illegal packed action");
                        chosen[indices[j]] = static_cast<int>(values[j]);
                    }
                };
                // Read native CUDA output without boxing each action in a Python int.
                using Actions = py::array_t<std::int64_t, py::array::c_style>;
                if (py::isinstance<Actions>(result)) {
                    const auto values = py::reinterpret_borrow<Actions>(result);
                    if (values.ndim() != 1 ||
                        reinterpret_cast<std::uintptr_t>(values.data()) % alignof(std::int64_t))
                        throw std::invalid_argument("expected aligned 1D actions");
                    accept(values.data(), static_cast<std::size_t>(values.size()));
                } else {
                    const auto values = result.cast<std::vector<int>>();
                    accept(values.data(), values.size());
                }
                pending[part] = py::none();
                indices.clear();
            }
            check_frame();
            auto *raw = reinterpret_cast<std::uint32_t *>(frame.mutable_data());
            {
                py::gil_scoped_release unlock;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
#endif
                for (int i = begin; i < end; ++i) {
                    auto &table = tables[i];
                    if (!table)
                        continue;
                    try {
                        if (chosen[i] >= 0)
                            table->choose(chosen[i]);
                        has_action[i] = table->advance();
                        if (has_action[i])
                            table->pack(raw + i * 96, seed, first);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
            }
            unsigned width = 0;
            for (int i = begin; i < end; ++i) {
                if (errors[i])
                    std::rethrow_exception(errors[i]);
                if (!tables[i])
                    continue;
                if (!has_action[i]) {
                    results[py::int_(tables[i]->job)] = tables[i]->summary();
                    tables[i].reset();
                    free[i / slots].push_back(i);
                    ++completed;
                    continue;
                }
                legal_sizes[i] = static_cast<int>(raw[i * 96 + 61]);
                width = std::max(width, raw[i * 96 + 61]);
                auto row = begin + indices.size();
                if (row != static_cast<std::size_t>(i))
                    std::memcpy(raw + row * 96, raw + i * 96, 96 * sizeof(std::uint32_t));
                indices.push_back(i);
            }
            if (!indices.empty())
                pending[part] =
                    chunks == 1 ? infer(indices.size(), width) : infer(indices.size(), width, begin, part);
        }
    }
    return results;
}
} // namespace cuda_tables
