#include "riichi/linear_policy.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace riichi;
using namespace riichi::linear;

RIICHI_TEST(linear_features_preserve_red_identity_and_observe_passed_tiles) {
    SeatObservation view;
    view.profile = RuleProfile::mahjong_soul_four_player();
    view.phase = Phase::Discard;
    view.live_remaining = 42;
    for (const auto n : {0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 27, 27, 4}) {
        RIICHI_REQUIRE(view.concealed.push_back(Tile{static_cast<TileType>(n)}));
    }
    RIICHI_REQUIRE(view.concealed.push_back(Tile{4, true}));
    const std::array actions{TurnAction{TurnActionKind::Discard, Tile{4}},
                             TurnAction{TurnActionKind::Discard, Tile{4, true}}};
    view.players[1].riichi = true;
    const auto risk = turn_features(view, actions);
    RIICHI_REQUIRE_EQ(risk[0][feature("red")], 0);
    RIICHI_REQUIRE_EQ(risk[1][feature("red")], 1);
    RIICHI_REQUIRE_EQ(risk[0][feature("tenpai")], 1);
    RIICHI_REQUIRE(risk[0][feature("danger")] > 0);
    SafeTiles passed{};
    passed[1].set(4);
    const auto safe = turn_features(view, actions, passed);
    RIICHI_REQUIRE_EQ(safe[0][feature("danger")], 0);
    RIICHI_REQUIRE_EQ(safe[0][feature("unsafe")], 0);
    Vector w{};
    w[feature("red")] = -2;
    RIICHI_REQUIRE_EQ(greedy(safe, w), 0U);
    auto reversed = actions;
    std::swap(reversed[0], reversed[1]);
    RIICHI_REQUIRE_EQ(greedy(turn_features(view, reversed, passed), w), 1U);
}

RIICHI_TEST(linear_public_rollout_handles_calls_turns_and_search) {
    std::size_t decisions = 0, searched = 0, reactions = 0;
    for (std::uint64_t seed = 0; seed < 40; ++seed) {
        Game game{RuleProfile::mahjong_soul_four_player()};
        game.reset_match(seed);
        for (int step = 0; game.phase() != Phase::Finished; ++step) {
            RIICHI_REQUIRE(step < 512);
            if (game.phase() == Phase::Discard) {
                const auto s = game.current_player();
                const auto view = observe_seat(game, s);
                const auto legal = game.legal_turn_actions();
                RIICHI_REQUIRE(!legal.empty());
                std::size_t i = 0;
                if (legal.size() > 1 && legal[0].kind != TurnActionKind::Tsumo) {
                    const auto rows = turn_features(view, legal.span());
                    RIICHI_REQUIRE_EQ(rows.size(), legal.size());
                    for (const auto &row : rows) {
                        for (double x : row) {
                            RIICHI_REQUIRE(std::isfinite(x));
                        }
                        searched += row[feature("next_outs")] > 0;
                    }
                    i = baseline(view, legal.span());
                    ++decisions;
                }
                RIICHI_REQUIRE(game.apply_turn_action(s, legal[i]));
            } else {
                FixedVector<Reaction, 4> selected;
                for (std::uint8_t s = 0; s < 4; ++s) {
                    const auto legal = game.legal_reactions(s);
                    if (legal.empty()) {
                        continue;
                    }
                    std::size_t i = 0;
                    if (legal.size() > 1) {
                        if (legal[1].kind == ReactionKind::Ron) {
                            i = 1;
                        } else {
                            const auto rows = reaction_features(observe_seat(game, s), legal.span());
                            RIICHI_REQUIRE_EQ(rows.size(), legal.size());
                            RIICHI_REQUIRE_EQ(rows[0][feature("call")], 0);
                            RIICHI_REQUIRE_EQ(rows[1][feature("call")], 1);
                            i = seed % 2 ? 1U : 0U;
                            ++reactions;
                        }
                    }
                    RIICHI_REQUIRE(selected.push_back(legal[i]));
                }
                RIICHI_REQUIRE(game.resolve_reactions(selected.span()));
            }
        }
    }
    RIICHI_REQUIRE(decisions > 200 && searched > 0 && reactions > 0);
}
} // namespace
