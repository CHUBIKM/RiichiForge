#include <cstdint>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "riichi/observation.hpp"
#include "riichi/discard_tables.hpp"
#include "riichi/match.hpp"
#include "cuda_tables.hpp"
#include "vector.hpp"

namespace py = pybind11;
using namespace riichi;

namespace {
RuleProfile select_profile(bool three_player, const std::string& rules) {
    if (rules == "mahjong_soul")
        return three_player ? RuleProfile::mahjong_soul_three_player()
                            : RuleProfile::mahjong_soul_four_player();
    if (rules == "mahjax_red_4p" && !three_player)
        return RuleProfile::mahjax_red_4p();
    throw py::value_error("unsupported rules or number of players");
}


template <typename T, std::size_t N>
std::vector<T> as_vector(const FixedVector<T, N>& values) {
    return {values.begin(), values.end()};
}

py::dict public_info(const Game& game, std::uint8_t seat) {
    const auto view = observe_seat(game, seat);
    py::dict info;
    info["version"] = kObservationVersion;
    info["seat"] = seat;
    info["player_count"] = view.profile.player_count;
    info["phase"] = view.phase;
    info["current_relative"] = view.current_relative;
    info["dealer_relative"] = view.dealer_relative;
    info["round_wind"] = view.round_wind;
    info["seat_wind"] = view.seat_wind;
    info["honba"] = view.honba;
    info["riichi_sticks"] = view.riichi_sticks;
    info["live_remaining"] = view.live_remaining;
    info["pending_tile"] = py::cast(view.pending_tile);
    info["pending_kind"] = view.pending_kind;
    info["temporary_furiten"] = view.temporary_furiten;
    info["riichi_furiten"] = view.riichi_furiten;
    info["concealed"] = as_vector(view.concealed);
    info["dora_indicators"] = as_vector(view.dora_indicators);
    py::list players;
    for (std::uint8_t i = 0; i < view.profile.player_count; ++i) {
        const auto& player = view.players[i];
        py::dict entry;
        entry["points"] = player.points;
        entry["riichi"] = player.riichi;
        entry["double_riichi"] = player.double_riichi;
        entry["ippatsu_active"] = player.ippatsu_active;
        entry["kita_count"] = player.kita_count;
        entry["melds"] = as_vector(player.melds);
        py::list river;
        for (const auto& discard : player.river) {
            river.append(py::make_tuple(discard.tile, discard.riichi_declaration, discard.called));
        }
        entry["river"] = river;
        players.append(entry);
    }
    info["players"] = players;
    return info;
}

} // namespace

PYBIND11_MODULE(mahjong_core, m) {
    riichi_py::bind_vector(m);
    m.doc() = "Seat-isolated C++20 riichi engine and in-place float32 observations";
    m.def("collect_cuda_tables", &cuda_tables::collect);
    m.def("collect_packed_tables",&cuda_tables::collect_packed,py::arg("jobs"),py::arg("workers"),
          py::arg("slots"),py::arg("limit"),py::arg("threads"),py::arg("seed"),
          py::arg("frame").noconvert(),py::arg("infer"),py::arg("chunks")=1);
    m.def("discard_tables", [] {
        py::array_t<std::uint64_t> table(kDiscardTableSize);
        auto* ptr = table.mutable_data();
        {
            py::gil_scoped_release unlock;
            fill_discard_tables(std::span<std::uint64_t,kDiscardTableSize>(ptr,kDiscardTableSize));
        }
        return table;
    });
    m.attr("OBSERVATION_VERSION") = kObservationVersion;
    m.attr("OBSERVATION_SHAPE") = py::make_tuple(kTileTypeCount, kObservationChannels);
    py::enum_<Phase>(m, "Phase")
        .value("DISCARD", Phase::Discard).value("REACTION", Phase::Reaction)
        .value("FINISHED", Phase::Finished);
    py::enum_<PendingKind>(m, "PendingKind")
        .value("NONE", PendingKind::None).value("DISCARD", PendingKind::Discard)
        .value("KITA", PendingKind::Kita).value("ADDED_KAN", PendingKind::AddedKan)
        .value("CLOSED_KAN", PendingKind::ClosedKan);
    py::enum_<EndReason>(m, "EndReason")
        .value("NONE", EndReason::None).value("TSUMO", EndReason::Tsumo)
        .value("RON", EndReason::Ron).value("EXHAUSTIVE_DRAW", EndReason::ExhaustiveDraw)
        .value("NAGASHI_MANGAN", EndReason::NagashiMangan)
        .value("NINE_TERMINALS", EndReason::NineTerminals).value("FOUR_WINDS", EndReason::FourWinds)
        .value("FOUR_RIICHI", EndReason::FourRiichi).value("FOUR_KANS", EndReason::FourKans)
        .value("TRIPLE_RON", EndReason::TripleRon);
    py::enum_<TurnActionKind>(m, "TurnActionKind")
        .value("DISCARD", TurnActionKind::Discard).value("RIICHI_DISCARD", TurnActionKind::RiichiDiscard)
        .value("TSUMO", TurnActionKind::Tsumo).value("CLOSED_KAN", TurnActionKind::ClosedKan)
        .value("ADDED_KAN", TurnActionKind::AddedKan).value("KITA", TurnActionKind::Kita)
        .value("NINE_TERMINALS", TurnActionKind::NineTerminals);
    py::enum_<ReactionKind>(m, "ReactionKind")
        .value("PASS", ReactionKind::Pass).value("RON", ReactionKind::Ron)
        .value("CHI", ReactionKind::Chi).value("PON", ReactionKind::Pon)
        .value("OPEN_KAN", ReactionKind::OpenKan);
    py::enum_<MeldKind>(m, "MeldKind")
        .value("SEQUENCE", MeldKind::Sequence).value("TRIPLET", MeldKind::Triplet)
        .value("QUAD", MeldKind::Quad);
    py::class_<Tile>(m, "Tile")
        .def_readonly("type", &Tile::type).def_readonly("red", &Tile::red);
    py::class_<Meld>(m, "Meld")
        .def_readonly("kind", &Meld::kind).def_readonly("tile", &Meld::tile)
        .def_readonly("open", &Meld::open).def_readonly("red_count", &Meld::red_count);
    py::class_<TurnAction>(m, "TurnAction")
        .def_readonly("kind", &TurnAction::kind).def_readonly("tile", &TurnAction::tile);
    py::class_<Reaction>(m, "Reaction")
        .def_readonly("player", &Reaction::player).def_readonly("kind", &Reaction::kind)
        .def_readonly("chi_start", &Reaction::chi_start).def_readonly("use_red", &Reaction::use_red);
    py::class_<Game>(m, "RiichiEngine")
        .def(py::init([](std::uint64_t seed, bool three_player, const std::string& rules) {
            Game game{select_profile(three_player, rules)};
            game.reset_match(seed);
            return game;
        }), py::arg("seed") = 0, py::arg("three_player") = false, py::arg("rules") = "mahjong_soul")
        .def("reset", &Game::reset_match, py::arg("seed"), py::arg("dealer") = 0,
             py::arg("round_wind") = kEast)
        .def_property_readonly("phase", &Game::phase)
        .def_property_readonly("current_player", &Game::current_player)
        .def_property_readonly("player_count", [](const Game& game) { return game.profile().player_count; })
        .def("observe_info", &public_info, py::arg("seat"))
        .def("get_improving_masks", [](const Game& game, std::uint8_t seat) {
            const auto view = observe_seat(game,seat);
            std::array<std::uint64_t,34> masks{};
            if (view.phase == Phase::Discard && view.current_relative == 0) {
                const auto analysis = HandAnalyzer::analyze_discards(
                    tile_counts(view.concealed.span()), view.players[0].melds.span(),
                    visible_tile_counts(view), view.profile);
                for (std::size_t i = 0; i < masks.size(); ++i) {
                    masks[i] = analysis.improving[i].to_ullong();
                }
            }
            return masks;
        }, py::arg("seat"))
        .def("get_discard_analysis", [](const Game& game, py::array out, std::uint8_t seat) {
            if (!out.dtype().is(py::dtype::of<float>()) || out.ndim() != 2 ||
                out.shape(0) != 34 || out.shape(1) != 2 || !out.writeable() ||
                !(out.flags() & py::array::c_style)) {
                throw py::value_error("analysis out must be writable native float32 C-contiguous [34,2]");
            }
            auto* ptr = static_cast<float*>(out.mutable_data());
            if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(float)) {
                throw py::value_error("unaligned analysis buffer");
            }
            const auto view = observe_seat(game,seat);
            for (int tile = 0; tile < 34; ++tile) { ptr[tile*2]=99; ptr[tile*2+1]=0; }
            if (view.phase == Phase::Discard && view.current_relative == 0) {
                const auto counts = tile_counts(view.concealed.span());
                const auto analysis = HandAnalyzer::analyze_discards(counts,view.players[0].melds.span(),
                                                                    visible_tile_counts(view),view.profile);
                for (int tile = 0; tile < 34; ++tile) {
                    ptr[tile*2]=static_cast<float>(analysis.shanten[static_cast<std::size_t>(tile)]);
                    ptr[tile*2+1]=static_cast<float>(analysis.ukeire[static_cast<std::size_t>(tile)]);
                }
            }
            return out;
        },py::arg("out").noconvert(),py::arg("seat"))
        .def("get_obs_matrix", [](const Game& game, py::array out, std::uint8_t seat, bool lookahead, bool defer_lookahead) {
            // py::array + noconvert intentionally rejects lists and dtype conversions.
            if (!out.dtype().is(py::dtype::of<float>()) || out.ndim() != 2 ||
                out.shape(0) != kTileTypeCount || out.shape(1) != kObservationChannels ||
                !(out.flags() & py::array::c_style) || !out.writeable()) {
                throw py::value_error("out must be a writable C-contiguous native float32 array of shape (34,64)");
            }
            auto* ptr = static_cast<float*>(out.mutable_data());
            if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(float) != 0) {
                throw py::value_error("out must be aligned for float32");
            }
            const auto view = observe_seat(game, seat);
            if (defer_lookahead && (!lookahead || view.profile.player_count != 4)) {
                throw py::value_error("deferred lookahead requires four-player lookahead");
            }
            encode_observation(view, std::span<float, kObservationSize>{ptr, kObservationSize},
                               lookahead && !defer_lookahead);
            if (defer_lookahead && view.phase == Phase::Discard && view.current_relative == 0) {
                // Temporary transport only. The CUDA encoder consumes and clears
                // both channels before either actor or replay sees these rows.
                const auto hand = tile_counts(view.concealed.span());
                const auto visible = visible_tile_counts(view);
                for (TileType t=0; t<34; ++t) {
                    ptr[t*64+48] = static_cast<float>(hand[t]);
                    ptr[t*64+49] = static_cast<float>(visible[t]);
                }
            }
            return out;
        }, py::arg("out").noconvert(), py::arg("seat"), py::arg("lookahead") = true,
           py::arg("defer_lookahead") = false)
        .def("legal_turn_actions", [](const Game& game) { return as_vector(game.legal_turn_actions()); })
        .def("legal_reactions", [](const Game& game, std::uint8_t seat) {
            if (seat >= game.profile().player_count) { throw py::value_error("invalid seat"); }
            return as_vector(game.legal_reactions(seat));
        })
        .def("apply_turn_action", &Game::apply_turn_action, py::arg("seat"), py::arg("action"))
        .def("resolve_reactions", [](Game& game, const std::vector<Reaction>& reactions) {
            return game.resolve_reactions(reactions);
        }, py::arg("reactions"))
        .def("result", [](const Game& game) {
            if (game.phase() != Phase::Finished) { throw py::value_error("hand is not finished"); }
            const auto& result = game.result();
            py::dict out;
            out["reason"] = result.reason;
            out["winners"] = as_vector(result.winners);
            out["loser"] = result.loser;
            out["point_deltas"] = result.point_deltas;
            out["win_han"] = result.win_han;
            out["win_yakuman"] = result.win_yakuman;
            out["dealer_continues"] = result.dealer_continues;
            return out;
        });
    py::class_<Match>(m, "MatchEngine")
        .def(py::init([](std::uint64_t seed, bool three_player, std::uint8_t dealer, const std::string& rules) {
            auto profile = select_profile(three_player, rules);
            profile.match.length = MatchLength::EastSouth;
            Match match{profile};
            match.reset(seed, dealer);
            return match;
        }), py::arg("seed") = 0, py::arg("three_player") = false, py::arg("dealer") = 0,
            py::arg("rules") = "mahjong_soul")
        .def("reset", &Match::reset, py::arg("seed"), py::arg("dealer") = 0)
        .def_property_readonly("game", [](Match& match) -> Game& { return match.game(); },
                               py::return_value_policy::reference_internal)
        .def_property_readonly("finished", &Match::finished)
        .def_property_readonly("round_index", &Match::round_index)
        .def_property_readonly("hand_index", &Match::hand_index)
        .def("advance", &Match::advance, py::arg("seed"))
        .def("settlement", [](const Match& match) {
            if (!match.finished() || !match.settlement().valid) {
                throw py::value_error("match has not reached a valid settlement");
            }
            const auto& result = match.settlement();
            py::dict out;
            out["oka"] = result.oka;
            out["raw_points"] = result.raw_points;
            out["placements"] = result.placements;
            out["score_tenths"] = result.score_tenths;
            return out;
        });
}
