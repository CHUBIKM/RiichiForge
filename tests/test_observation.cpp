#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>

#include "riichi/observation.hpp"
#include "test_framework.hpp"

namespace {
using namespace riichi;

TileCounts counts(std::initializer_list<TileType> tiles) {
    TileCounts result{};
    for (const auto tile : tiles) { ++result[tile]; }
    return result;
}

float feature(const std::array<float, kObservationSize>& obs, TileType tile, std::size_t channel) {
    return obs[static_cast<std::size_t>(tile) * kObservationChannels + channel];
}

} // namespace

RIICHI_TEST(shanten_covers_standard_special_open_and_invalid_hands) {
    const auto profile = RuleProfile::mahjong_soul_four_player();
    auto standard = counts({0,1,2,9,10,11,18,19,20,27,27,27,31,31});
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(standard, {}, profile), -1);
    --standard[31];
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(standard, {}, profile), 0);
    auto seven = counts({0,0,4,4,9,9,13,13,18,18,22,22,31});
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(seven, {}, profile), 0);
    ++seven[31];
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(seven, {}, profile), -1);
    auto orphans = counts({0,8,9,17,18,26,27,28,29,30,31,32,33});
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(orphans, {}, profile), 0);
    ++orphans[33];
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(orphans, {}, profile), -1);
    const std::array<Meld,1> melds{Meld{.kind=MeldKind::Quad, .tile=27, .open=false}};
    const auto open = counts({0,1,2,9,10,11,18,19,20,31});
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(open, melds, profile), 0);
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(TileCounts{}, {}, profile), 99);
    auto invalid = standard;
    invalid[27] = 5;
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(invalid, {}, profile), 99);
    auto sanma = RuleProfile::mahjong_soul_three_player();
    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(standard, {}, sanma), 99);
}

RIICHI_TEST(shanten_agari_tenpai_agreement_on_seeded_hands) {
    for (const auto& profile : {RuleProfile::mahjong_soul_four_player(),
                                RuleProfile::mahjong_soul_three_player()}) {
        for (std::uint64_t seed = 0; seed < 128; ++seed) {
            Game game{profile};
            game.reset_match(seed);
            for (std::uint8_t seat = 0; seat < profile.player_count; ++seat) {
                const auto hand = tile_counts(game.player(seat).concealed.span());
                const auto value = HandAnalyzer::shanten(hand, {}, profile);
                RIICHI_REQUIRE(value >= -1 && value <= 8);
                RIICHI_REQUIRE_EQ(value == -1, HandAnalyzer::is_agari(hand, {}, profile));
                if (count_tiles(hand) == 13) {
                    RIICHI_REQUIRE_EQ(value == 0, HandAnalyzer::is_tenpai(hand, {}, profile));
                }
            }
        }
    }
}

RIICHI_TEST(observation_has_relative_public_players_and_own_hand_only) {
    for (const auto& profile : {RuleProfile::mahjong_soul_four_player(),
                                RuleProfile::mahjong_soul_three_player()}) {
        Game game{profile};
        game.reset_match(47, 1, kSouth);
        for (std::uint8_t seat = 0; seat < profile.player_count; ++seat) {
            const auto view = observe_seat(game, seat);
            RIICHI_REQUIRE_EQ(view.concealed.size(), game.player(seat).concealed.size());
            RIICHI_REQUIRE_EQ(view.round_wind, kSouth);
            RIICHI_REQUIRE_EQ(view.dealer_relative, (1 + profile.player_count - seat) % profile.player_count);
            const auto hand = tile_counts(game.player(seat).concealed.span());
            std::array<float, kObservationSize> obs{};
            encode_observation(view, obs, false);
            for (TileType tile = 0; tile < 34; ++tile) {
                for (std::size_t k = 0; k < 4; ++k) {
                    RIICHI_REQUIRE_EQ(feature(obs, tile, k), hand[tile] > k ? 1.0F : 0.0F);
                }
            }
            const auto visible = visible_tile_counts(view);
            RIICHI_REQUIRE_EQ(count_tiles(visible), count_tiles(hand) + 1);
        }
        bool rejected = false;
        try { static_cast<void>(observe_seat(game, profile.player_count)); }
        catch (const std::invalid_argument&) { rejected = true; }
        RIICHI_REQUIRE(rejected);
    }
}

RIICHI_TEST(shanten_matches_constructed_wins_and_all_single_tile_removals) {
    std::mt19937 rng{20261109};
    for (const auto& profile : {RuleProfile::mahjong_soul_four_player(),
                                RuleProfile::mahjong_soul_three_player()}) {
        int accepted = 0;
        for (int attempt = 0; attempt < 10000 && accepted < 128; ++attempt) {
            TileCounts hand{};
            for (int group = 0; group < 4; ++group) {
                const auto tile = static_cast<TileType>(rng() % 34);
                if (rng() % 2 && profile.sequence_allowed(tile)) {
                    ++hand[tile]; ++hand[tile + 1]; ++hand[tile + 2];
                } else {
                    hand[tile] += 3;
                }
            }
            hand[rng() % 34] += 2;
            bool valid = true;
            for (TileType tile = 0; tile < 34; ++tile) {
                valid &= hand[tile] <= profile.copies[tile];
            }
            if (!valid) { continue; }
            ++accepted;
            RIICHI_REQUIRE(HandAnalyzer::is_agari(hand, {}, profile));
            RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(hand, {}, profile), -1);
            for (TileType tile = 0; tile < 34; ++tile) {
                if (!hand[tile]) { continue; }
                --hand[tile];
                RIICHI_REQUIRE(HandAnalyzer::is_tenpai(hand, {}, profile));
                RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(hand, {}, profile), 0);
                ++hand[tile];
            }
        }
        RIICHI_REQUIRE_EQ(accepted, 128);
    }
}

RIICHI_TEST(observation_counts_called_discards_quads_kita_and_red_once) {
    SeatObservation view{};
    view.profile = RuleProfile::mahjong_soul_four_player();
    RIICHI_REQUIRE(view.concealed.push_back(Tile{.type=4, .red=true}));
    RIICHI_REQUIRE(view.players[1].river.push_back(Discard{.tile=Tile{.type=13, .red=true}, .called=true}));
    RIICHI_REQUIRE(view.players[2].melds.push_back(Meld{.kind=MeldKind::Triplet, .tile=13, .open=true, .red_count=1}));
    RIICHI_REQUIRE(view.players[3].melds.push_back(Meld{.kind=MeldKind::Quad, .tile=31, .open=false}));
    view.players[0].kita_count = 1;
    const auto visible = visible_tile_counts(view);
    RIICHI_REQUIRE_EQ(visible[13], 3);
    RIICHI_REQUIRE_EQ(visible[31], 4);
    RIICHI_REQUIRE_EQ(visible[30], 1);
    std::array<float,kObservationSize> obs{};
    encode_observation(view, obs, false);
    RIICHI_REQUIRE_EQ(feature(obs, 4, 10), 0.25F);
    RIICHI_REQUIRE_EQ(feature(obs, 13, 11), 0.25F);
    RIICHI_REQUIRE_EQ(feature(obs, 31, 7), 1.0F);
}

RIICHI_TEST(lookahead_uses_visible_remaining_copies_and_discards_stay_visible) {
    SeatObservation view{};
    view.profile = RuleProfile::mahjong_soul_four_player();
    view.phase = Phase::Discard;
    // Discard east -> 123m 123p 123s 789s + white, a white-only wait.
    for (const TileType tile : std::array<TileType,14>{0,1,2,9,10,11,18,19,20,24,25,26,31,27}) {
        RIICHI_REQUIRE(view.concealed.push_back(Tile{.type=tile}));
    }
    std::array<float,kObservationSize> obs{};
    encode_observation(view, obs);
    RIICHI_REQUIRE_EQ(feature(obs, 27, 48), 1.0F);
    RIICHI_REQUIRE_EQ(feature(obs, 27, 57), 1.0F); // 3 remaining whites -> bucket 1.
    for (int i = 0; i < 3; ++i) {
        RIICHI_REQUIRE(view.players[1].river.push_back(Discard{.tile=Tile{.type=31}}));
    }
    encode_observation(view, obs);
    RIICHI_REQUIRE_EQ(feature(obs, 27, 56), 1.0F); // All whites visible: zero live outs.
    RIICHI_REQUIRE_EQ(feature(obs, 27, 57), 0.0F);
    for (const auto value : obs) { RIICHI_REQUIRE(std::isfinite(value)); }
    // Off-turn seats must not receive hypothetical discard features.
    view.current_relative = 1;
    encode_observation(view, obs);
    for (TileType tile = 0; tile < 34; ++tile) {
        for (std::size_t channel = 56; channel < 64; ++channel) {
            RIICHI_REQUIRE_EQ(feature(obs, tile, channel), 0.0F);
        }
    }
}

RIICHI_TEST(in_flight_kan_declarations_are_public_without_double_counting) {
    SeatObservation view{};
    view.profile = RuleProfile::mahjong_soul_four_player();
    view.phase = Phase::Reaction;
    view.pending_tile = Tile{.type=13, .red=true};
    view.pending_kind = PendingKind::ClosedKan;
    RIICHI_REQUIRE_EQ(visible_tile_counts(view)[13], 4);
    std::array<float,kObservationSize> obs{};
    encode_observation(view, obs, false);
    RIICHI_REQUIRE_EQ(feature(obs, 13, 11), 0.25F);
    view.pending_kind = PendingKind::AddedKan;
    RIICHI_REQUIRE(view.players[1].melds.push_back(Meld{.kind=MeldKind::Triplet, .tile=13, .open=true}));
    RIICHI_REQUIRE_EQ(visible_tile_counts(view)[13], 4);
    view.players[1].melds.clear();
    view.pending_kind = PendingKind::Discard;
    RIICHI_REQUIRE(view.players[1].river.push_back(Discard{.tile=*view.pending_tile}));
    RIICHI_REQUIRE_EQ(visible_tile_counts(view)[13], 1);
    encode_observation(view, obs, false);
    RIICHI_REQUIRE_EQ(feature(obs, 13, 11), 0.25F);
}

RIICHI_TEST(cached_shanten_and_batched_ukeire_match_slow_dfs) {
    auto custom = RuleProfile::mahjong_soul_four_player();
    custom.copies[4] = 0;
    custom.red_copies[4] = 0;
    RIICHI_REQUIRE(custom.is_valid());
    // Alternating sequence masks exercises rule-sensitive cache keys.
    for (std::uint64_t seed = 0; seed < 48; ++seed) {
        for (const auto& profile : {RuleProfile::mahjong_soul_four_player(),
                                    RuleProfile::mahjong_soul_three_player(), custom}) {
            Game game{profile};
            game.reset_match(seed);
            const auto view = observe_seat(game, 0);
            const auto original = tile_counts(view.concealed.span());
            const auto visible = visible_tile_counts(view);
            const auto batch = HandAnalyzer::analyze_discards(original, {}, visible, profile);
            auto after = original;
            for (TileType discard = 0; discard < 34; ++discard) {
                if (!after[discard]) {
                    RIICHI_REQUIRE_EQ(batch.shanten[discard], 99);
                    continue;
                }
                --after[discard];
                const auto expected = HandAnalyzer::shanten_reference(after, {}, profile);
                RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(after, {}, profile), expected);
                RIICHI_REQUIRE_EQ(batch.shanten[discard], expected);
                int ukeire = 0;
                for (TileType draw = 0; draw < 34; ++draw) {
                    if (visible[draw] >= profile.copies[draw]) { continue; }
                    ++after[draw];
                    const auto ref = HandAnalyzer::shanten_reference(after, {}, profile);
                    RIICHI_REQUIRE_EQ(HandAnalyzer::shanten(after, {}, profile), ref);
                    RIICHI_REQUIRE_EQ(batch.improving[discard][draw], ref < expected);
                    if (ref < expected) { ukeire += profile.copies[draw]-visible[draw]; }
                    --after[draw];
                }
                RIICHI_REQUIRE_EQ(batch.ukeire[discard], ukeire);
                ++after[discard];
            }
        }
    }
}

RIICHI_TEST(cached_shanten_open_hands_and_batch_validation) {
    const auto profile = RuleProfile::mahjong_soul_four_player();
    const std::array<Meld,1> melds{Meld{.kind=MeldKind::Quad,.tile=27,.open=false}};
    auto hand = counts({0,1,2,9,10,11,18,19,20,31,33});
    auto visible = hand;
    visible[27] = 4;
    const auto batch = HandAnalyzer::analyze_discards(hand,melds,visible,profile);
    for (TileType discard = 0; discard < 34; ++discard) {
        if (!hand[discard]) { continue; }
        --hand[discard];
        RIICHI_REQUIRE_EQ(batch.shanten[discard],HandAnalyzer::shanten_reference(hand,melds,profile));
        int expected_ukeire = 0;
        for (TileType draw = 0; draw < 34; ++draw) {
            if (visible[draw] >= profile.copies[draw]) { continue; }
            ++hand[draw];
            if (HandAnalyzer::shanten_reference(hand,melds,profile) < batch.shanten[discard]) {
                expected_ukeire += profile.copies[draw]-visible[draw];
            }
            --hand[draw];
        }
        RIICHI_REQUIRE_EQ(batch.ukeire[discard],expected_ukeire);
        ++hand[discard];
    }
    visible[27] = 3; // Own physical quad cannot be less visible than four.
    const auto invalid = HandAnalyzer::analyze_discards(hand,melds,visible,profile);
    for (const auto value : invalid.shanten) { RIICHI_REQUIRE_EQ(value,99); }
}

RIICHI_TEST(discard_frontiers_match_scalar_dp_with_variable_melds_and_dead_tiles) {
    // Exercise flushes, dense groups, depleted draws, red fives and all counts
    // of fixed melds, including the two-tile concealed remainder after four calls.
    std::mt19937 rng(20261212);
    for (int i = 0; i < 10000; ++i) {
        const auto profile = i % 2 == 0 ? RuleProfile::mahjong_soul_four_player()
                                        : RuleProfile::mahjong_soul_three_player();
        const int n = i % 5;
        MeldList melds;
        TileCounts hand{}, visible{};
        for (int j = 0; j < n; ++j) {
            const auto tile = static_cast<TileType>(kEast + j);
            const bool kan = rng()%2 == 0;
            RIICHI_REQUIRE(melds.push_back(Meld{kan ? MeldKind::Quad : MeldKind::Triplet,tile,true}));
            visible[tile] = kan ? 4 : 3;
        }
        for (int remaining = 14-3*n; remaining > 0;) {
            const auto t = static_cast<TileType>(i%3 ? rng()%34 : 9+rng()%9);
            if (visible[t] >= profile.copies[t]) { continue; }
            ++visible[t];
            ++hand[t];
            --remaining;
        }
        for (TileType t = 0; t < 34; ++t) {
            visible[t] = static_cast<std::uint8_t>(visible[t] + rng()%(profile.copies[t]+1-visible[t]));
        }
        const auto a = HandAnalyzer::analyze_discards(hand, melds.span(), visible, profile);
        for (TileType d = 0; d < 34; ++d) {
            if (!hand[d]) { RIICHI_REQUIRE_EQ(a.shanten[d],99); continue; }
            --hand[d];
            const auto s = HandAnalyzer::shanten(hand, melds.span(), profile);
            RIICHI_REQUIRE_EQ(s,a.shanten[d]);
            int u = 0;
            for (TileType t = 0; t < 34; ++t) {
                if (visible[t] == profile.copies[t]) { continue; }
                ++hand[t];
                if (HandAnalyzer::shanten(hand, melds.span(), profile) < s) {
                    u += profile.copies[t] - visible[t];
                }
                --hand[t];
            }
            RIICHI_REQUIRE_EQ(u,a.ukeire[d]);
            ++hand[d];
        }
    }
}
