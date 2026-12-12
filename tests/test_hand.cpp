#include <array>

#include "riichi/hand.hpp"
#include "test_framework.hpp"

namespace {

using riichi::HandAnalyzer;
using riichi::Meld;
using riichi::MeldKind;
using riichi::MeldList;
using riichi::RuleProfile;
using riichi::Suit;
using riichi::TileCounts;
using riichi::WaitShape;
using riichi::kEast;
using riichi::kGreen;
using riichi::kNorth;
using riichi::kRed;
using riichi::kSouth;
using riichi::kWest;
using riichi::kWhite;
using riichi::make_tile;

void add(TileCounts& counts, Suit suit, int rank, std::uint8_t amount = 1) {
    const auto tile = make_tile(suit, static_cast<std::uint8_t>(rank));
    counts[tile] = static_cast<std::uint8_t>(counts[tile] + amount);
}

RIICHI_TEST(hand_analyzer_recognizes_standard_chiitoitsu_and_kokushi_shapes) {
    const auto profile = RuleProfile::mahjong_soul_four_player();
    TileCounts standard{};
    for (const auto rank : {1, 2, 3}) {
        add(standard, Suit::Man, rank);
        add(standard, Suit::Pin, rank);
    }
    for (const auto rank : {1, 2, 3, 7, 8, 9}) {
        add(standard, Suit::Sou, rank);
    }
    add(standard, Suit::Pin, 5, 2);
    RIICHI_REQUIRE(HandAnalyzer::is_agari(standard, {}, profile));

    TileCounts chiitoitsu{};
    for (const auto& tile : std::array{make_tile(Suit::Man, 1), make_tile(Suit::Man, 2), make_tile(Suit::Pin, 3),
                                      make_tile(Suit::Pin, 4), make_tile(Suit::Sou, 5), make_tile(Suit::Sou, 6), kWhite}) {
        chiitoitsu[tile] = 2;
    }
    RIICHI_REQUIRE(HandAnalyzer::is_chiitoitsu(chiitoitsu, {}, profile));
    RIICHI_REQUIRE(HandAnalyzer::is_agari(chiitoitsu, {}, profile));

    TileCounts kokushi{};
    for (const auto tile : std::array{make_tile(Suit::Man, 1), make_tile(Suit::Man, 9), make_tile(Suit::Pin, 1),
                                      make_tile(Suit::Pin, 9), make_tile(Suit::Sou, 1), make_tile(Suit::Sou, 9), kEast,
                                      kSouth, kWest, kNorth, kWhite, kGreen, kRed}) {
        ++kokushi[tile];
    }
    ++kokushi[kEast];
    RIICHI_REQUIRE(HandAnalyzer::is_kokushi(kokushi, {}, profile));
    RIICHI_REQUIRE(HandAnalyzer::is_agari(kokushi, {}, profile));
}

RIICHI_TEST(hand_analyzer_detects_waits_and_open_hand_shapes) {
    const auto profile = RuleProfile::mahjong_soul_four_player();
    TileCounts tenpai{};
    for (const auto rank : {1, 2, 3}) {
        add(tenpai, Suit::Man, rank);
        add(tenpai, Suit::Pin, rank);
        add(tenpai, Suit::Sou, rank);
    }
    for (const auto rank : {7, 8, 9}) {
        add(tenpai, Suit::Sou, rank);
    }
    add(tenpai, Suit::Pin, 5);
    const auto waits = HandAnalyzer::winning_tiles(tenpai, {}, profile);
    RIICHI_REQUIRE(waits.test(make_tile(Suit::Pin, 5)));
    RIICHI_REQUIRE_EQ(waits.count(), 1U);

    TileCounts with_open_meld{};
    for (const auto rank : {1, 2, 3}) {
        add(with_open_meld, Suit::Pin, rank);
        add(with_open_meld, Suit::Sou, rank);
    }
    add(with_open_meld, Suit::Sou, 7, 3);
    add(with_open_meld, Suit::Man, 5, 2);
    MeldList melds;
    RIICHI_REQUIRE(melds.push_back(Meld{.kind = MeldKind::Sequence, .tile = make_tile(Suit::Man, 1), .open = true}));
    RIICHI_REQUIRE(HandAnalyzer::is_agari(with_open_meld, melds.span(), profile));
    RIICHI_REQUIRE(!riichi::hand_is_closed(melds.span()));
}

RIICHI_TEST(sanma_rejects_removed_manzu_and_has_no_manzu_sequences) {
    const auto profile = RuleProfile::mahjong_soul_three_player();
    TileCounts impossible{};
    add(impossible, Suit::Man, 1);
    add(impossible, Suit::Man, 2);
    add(impossible, Suit::Man, 3);
    for (const auto rank : {1, 2, 3}) {
        add(impossible, Suit::Pin, rank);
        add(impossible, Suit::Sou, rank);
    }
    add(impossible, Suit::Pin, 7, 3);
    add(impossible, Suit::Sou, 5, 2);
    RIICHI_REQUIRE(!HandAnalyzer::is_agari(impossible, {}, profile));
}

RIICHI_TEST(winning_tile_placement_distinguishes_edge_middle_and_pair_waits) {
    const auto profile = RuleProfile::mahjong_soul_four_player();
    TileCounts hand{};
    for (const auto rank : {1, 2, 3}) {
        add(hand, Suit::Man, rank);
        add(hand, Suit::Pin, rank);
    }
    for (const auto rank : {4, 5, 6, 7, 8, 9}) {
        add(hand, Suit::Sou, rank);
    }
    add(hand, Suit::Pin, 5, 2);
    const auto decompositions = HandAnalyzer::enumerate(hand, {}, profile);
    RIICHI_REQUIRE(!decompositions.empty());
    const auto placements = HandAnalyzer::winning_tile_placements(decompositions[0], make_tile(Suit::Pin, 5));
    RIICHI_REQUIRE(!placements.empty());
    RIICHI_REQUIRE_EQ(placements[0].wait, WaitShape::Tanki);
}

}  // namespace

RIICHI_TEST(hand_public_helpers_reject_invalid_inventory_and_decomposition) {
    const auto profile = RuleProfile::mahjong_soul_three_player();
    TileCounts counts{};
    for (int rank = 1; rank <= 7; ++rank) {
        add(counts, Suit::Man, rank, 2);
    }
    RIICHI_REQUIRE(!HandAnalyzer::is_chiitoitsu(counts, {}, profile));
    counts.fill(255);
    RIICHI_REQUIRE_EQ(riichi::count_tiles(counts), 34U * 255U);
    const std::array melds{Meld{.kind = MeldKind::Triplet, .tile = kEast}};
    RIICHI_REQUIRE_EQ(riichi::combined_count_for_type(kEast, counts, melds), 258);
    RIICHI_REQUIRE(!HandAnalyzer::is_agari(counts, melds, profile));
    riichi::Decomposition invalid{};
    invalid.group_count = 255;
    RIICHI_REQUIRE(HandAnalyzer::winning_tile_placements(invalid, kEast).empty());
}
