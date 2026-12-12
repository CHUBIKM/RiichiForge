#pragma once

#include "riichi/linear_policy.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>
#include <utility>

// The external simulator uses 0..33 for normal tiles and 34..36 for red fives.
// Only the local seat's tiles and the public event projection cross this API.
namespace public_linear {
using namespace riichi;
using namespace riichi::linear;
namespace py = pybind11;

inline Tile tile(int code) {
    if (code < 0 || code >= 37) {
        throw py::value_error("bad tile");
    }
    if (code >= 34) {
        return Tile{static_cast<TileType>(4 + (code - 34) * 9), true};
    }
    return Tile{static_cast<TileType>(code)};
}

template <class List, class T> void add(List &list, const T &item) {
    if (!list.push_back(item)) {
        throw py::value_error("too many public items");
    }
}

inline SeatObservation read_view(const py::dict &data, SafeTiles &safe) {
    SeatObservation v;
    v.profile = RuleProfile::mahjong_soul_four_player();
    v.seat = data["seat"].cast<std::uint8_t>();
    const auto dealer = data["dealer"].cast<unsigned>();
    v.round_wind = data["round_wind"].cast<TileType>();
    v.live_remaining = data["remaining"].cast<std::uint8_t>();
    if (v.seat > 3 || dealer > 3 || !is_wind(v.round_wind) || v.live_remaining > 70) {
        throw py::value_error("bad public context");
    }
    v.dealer_relative = static_cast<std::uint8_t>((dealer + 4 - v.seat) % 4);
    v.seat_wind = static_cast<TileType>(kEast + (4 - v.dealer_relative) % 4);
    for (int code : data["hand"].cast<std::vector<int>>()) {
        add(v.concealed, tile(code));
    }
    for (int code : data["indicators"].cast<std::vector<int>>()) {
        add(v.dora_indicators, tile(code));
    }
    auto players = data["players"].cast<std::array<py::dict, 4>>();
    for (std::size_t s = 0; s < 4; ++s) {
        auto &p = v.players[(s + 4 - v.seat) % 4];
        auto &source = players[s];
        p.points = source["points"].cast<int>();
        if (p.points < -1000000 || p.points > 1000000) {
            throw py::value_error("invalid points");
        }
        p.riichi = source["riichi"].cast<bool>();
        p.ippatsu_active = source["ippatsu"].cast<bool>();
        for (int t : source["safe"].cast<std::vector<int>>()) {
            safe[s].set(tile(t).type);
        }
        const auto declaration = source["reach_index"].cast<int>();
        for (auto [t, called] : source["river"].cast<std::vector<std::pair<int, bool>>>()) {
            add(p.river, Discard{tile(t), static_cast<int>(p.river.size()) == declaration, called});
        }
        using PublicMeld = std::tuple<int, int, bool, int>;
        for (auto [kind, t, open, red] : source["melds"].cast<std::vector<PublicMeld>>()) {
            if (kind < 0 || kind > 2 || red < 0 || red > 1) {
                throw py::value_error("bad meld");
            }
            const Meld meld{static_cast<MeldKind>(kind), tile(t).type, open, static_cast<std::uint8_t>(red)};
            if (!meld_is_valid(meld, v.profile)) {
                throw py::value_error("invalid meld");
            }
            add(p.melds, meld);
        }
    }
    for (auto n : visible_tile_counts(v)) {
        if (n > 4) {
            throw py::value_error("five copies");
        }
    }
    return v;
}

inline std::pair<int, int> choose(const py::dict &data, const std::vector<std::pair<int, int>> &options,
                                  const Vector &weights) {
    SafeTiles safe{};
    auto v = read_view(data, safe);
    auto hand = tile_counts(v.concealed.span());
    if (data["pending"].is_none()) {
        v.phase = Phase::Discard;
        TurnActionList actions;
        std::vector<std::pair<int, int>> filtered;
        for (auto [kind, t] : options) {
            if (kind != 0 && kind != 1 && kind != 3 && kind != 4 && kind != 6) {
                throw py::value_error("unknown turn");
            }
            const auto item = kind == 6 ? Tile{} : tile(t);
            if (kind != 6 && !hand[item.type]) {
                throw py::value_error("missing tile");
            }
            if (kind == 1) {
                --hand[item.type];
                const auto ready = HandAnalyzer::is_tenpai(hand, v.players[0].melds.span(), v.profile);
                ++hand[item.type];
                if (!ready) {
                    continue;
                }
            }
            add(actions, TurnAction{static_cast<TurnActionKind>(kind), item});
            filtered.emplace_back(kind, t);
        }
        return filtered.at(
            greedy(turn_features(v, actions.span(), safe, true, has_deep_weights(weights)), weights));
    }
    v.phase = Phase::Reaction;
    v.pending_tile = tile(data["pending"].cast<int>());
    ReactionList actions;
    for (auto [kind, t] : options) {
        if (kind != 7 && kind != 9 && kind != 10 && kind != 11) {
            throw py::value_error("unknown reaction");
        }
        const auto start = kind == 9 ? tile(t).type : kInvalidTile;
        if (kind == 9 && (!v.profile.sequence_allowed(start) || v.pending_tile->type < start ||
                          v.pending_tile->type > start + 2)) {
            throw py::value_error("bad chi");
        }
        add(actions, Reaction{v.seat, static_cast<ReactionKind>(kind - 7), start});
    }
    return options.at(greedy(reaction_features(v, actions.span()), weights));
}
} // namespace public_linear
