#include "riichi/scoring.hpp"
#include "test_framework.hpp"

namespace {

using riichi::make_tile;
using riichi::RuleProfile;
using riichi::ScoreContext;
using riichi::Scorer;
using riichi::Suit;
using riichi::TileCounts;
using riichi::WinMethod;
using riichi::Yaku;

void add(TileCounts &counts, Suit suit, int rank, std::uint8_t amount = 1) {
  const auto tile = make_tile(suit, static_cast<std::uint8_t>(rank));
  counts[tile] = static_cast<std::uint8_t>(counts[tile] + amount);
}

TileCounts local_event_hand() {
  TileCounts hand{};
  for (const auto rank : {1, 2, 3}) {
    add(hand, Suit::Man, rank);
  }
  for (const auto rank : {2, 3, 4, 4, 5, 6}) {
    add(hand, Suit::Pin, rank);
  }
  for (const auto rank : {7, 8, 9}) {
    add(hand, Suit::Sou, rank);
  }
  add(hand, Suit::Man, 5, 2);
  return hand;
}

TileCounts wheel(Suit suit) {
  TileCounts hand{};
  for (int rank = 2; rank <= 8; ++rank) {
    add(hand, suit, rank, 2);
  }
  return hand;
}

RIICHI_TEST(scorer_calculates_closed_riichi_pinfu_tanyao_hand) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  TileCounts hand{};
  for (const auto rank : {2, 3, 4}) {
    add(hand, Suit::Man, rank);
    add(hand, Suit::Pin, rank + 1);
    add(hand, Suit::Sou, rank + 2);
  }
  for (const auto rank : {6, 7, 8}) {
    add(hand, Suit::Sou, rank);
  }
  add(hand, Suit::Pin, 5, 2);

  ScoreContext context{};
  context.method = WinMethod::Ron;
  context.winning_tile = make_tile(Suit::Man, 2);
  context.riichi = true;
  context.aka_dora_count = 1;
  const auto score = Scorer::score(hand, {}, profile, context);

  RIICHI_REQUIRE(score.valid);
  RIICHI_REQUIRE(score.has(Yaku::Riichi));
  RIICHI_REQUIRE(score.has(Yaku::Pinfu));
  RIICHI_REQUIRE(score.has(Yaku::Tanyao));
  RIICHI_REQUIRE(score.has(Yaku::AkaDora));
  RIICHI_REQUIRE_EQ(score.han, 4);
  RIICHI_REQUIRE_EQ(score.fu, 30);
  RIICHI_REQUIRE_EQ(score.basic_points, 1920);
}

RIICHI_TEST(scorer_uses_chiitoitsu_fixed_fu_and_rejects_dora_only_hand) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  TileCounts chiitoitsu{};
  for (const auto tile :
       {make_tile(Suit::Man, 2), make_tile(Suit::Man, 3),
        make_tile(Suit::Pin, 4), make_tile(Suit::Pin, 5),
        make_tile(Suit::Sou, 6), make_tile(Suit::Sou, 7), riichi::kWhite}) {
    chiitoitsu[tile] = 2;
  }
  ScoreContext context{};
  context.method = WinMethod::Tsumo;
  context.winning_tile = riichi::kWhite;
  const auto score = Scorer::score(chiitoitsu, {}, profile, context);
  RIICHI_REQUIRE(score.valid);
  RIICHI_REQUIRE(score.has(Yaku::Chiitoitsu));
  RIICHI_REQUIRE_EQ(score.fu, 25);

  TileCounts no_yaku{};
  for (const auto rank : {1, 2, 3}) {
    add(no_yaku, Suit::Man, rank);
    add(no_yaku, Suit::Pin, rank);
  }
  for (const auto rank : {4, 5, 6, 7, 8, 9}) {
    add(no_yaku, Suit::Sou, rank);
  }
  add(no_yaku, Suit::Pin, 5, 2);
  ScoreContext no_yaku_context{};
  no_yaku_context.winning_tile = make_tile(Suit::Pin, 5);
  no_yaku_context.dora_indicators[0] = make_tile(Suit::Pin, 4);
  no_yaku_context.dora_indicator_count = 1;
  RIICHI_REQUIRE(!Scorer::score(no_yaku, {}, profile, no_yaku_context).valid);
}

RIICHI_TEST(scorer_compares_seven_pairs_with_standard_decompositions) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  TileCounts hand{};
  for (const auto rank : {1, 2, 3}) {
    add(hand, Suit::Man, rank, 2);
    add(hand, Suit::Pin, rank, 2);
  }
  add(hand, Suit::Sou, 5, 2);
  ScoreContext context{};
  context.winning_tile = make_tile(Suit::Man, 1);
  const auto score = Scorer::score(hand, {}, profile, context);
  RIICHI_REQUIRE(score.valid);
  RIICHI_REQUIRE(score.has(Yaku::Ryanpeikou));
  RIICHI_REQUIRE(score.has(Yaku::Pinfu));
  RIICHI_REQUIRE(!score.has(Yaku::Chiitoitsu));
  RIICHI_REQUIRE_EQ(score.han, 4);
  RIICHI_REQUIRE_EQ(score.fu, 30);
  RIICHI_REQUIRE_EQ(score.basic_points, 1920);
}

RIICHI_TEST(scorer_rejects_out_of_bounds_context_and_payment_players) {
  const auto profile = RuleProfile::mahjong_soul_four_player();
  const auto hand = wheel(Suit::Pin);
  ScoreContext valid{};
  valid.winning_tile = make_tile(Suit::Pin, 2);
  const auto score = Scorer::score(hand, {}, profile, valid);
  RIICHI_REQUIRE(score.valid);
  for (int field = 0; field < 5; ++field) {
    auto context = valid;
    if (field == 0) context.seat_wind = riichi::kInvalidTile;
    if (field == 1) context.round_wind = riichi::kInvalidTile;
    if (field == 2) context.winning_tile = riichi::kEast;
    if (field == 3) context.dora_indicator_count = 6;
    if (field == 4) context.ura_dora_indicator_count = 6;
    RIICHI_REQUIRE(!Scorer::score(hand, {}, profile, context).valid);
  }
  auto invalid_profile = profile;
  invalid_profile.player_count = 5;
  RIICHI_REQUIRE(!Scorer::payments(score, invalid_profile, WinMethod::Tsumo,
                                  4, std::nullopt, 0, 0).valid);
}

RIICHI_TEST(scorer_recognizes_double_kokushi_and_sanma_tsumo_loss) {
  const auto four_player = RuleProfile::mahjong_soul_four_player();
  TileCounts kokushi{};
  for (const auto tile :
       {make_tile(Suit::Man, 1), make_tile(Suit::Man, 9),
        make_tile(Suit::Pin, 1), make_tile(Suit::Pin, 9),
        make_tile(Suit::Sou, 1), make_tile(Suit::Sou, 9), riichi::kEast,
        riichi::kSouth, riichi::kWest, riichi::kNorth, riichi::kWhite,
        riichi::kGreen, riichi::kRed}) {
    ++kokushi[tile];
  }
  ++kokushi[riichi::kEast];
  ScoreContext context{};
  context.method = WinMethod::Ron;
  context.winning_tile = riichi::kEast;
  const auto score = Scorer::score(kokushi, {}, four_player, context);
  RIICHI_REQUIRE(score.valid);
  RIICHI_REQUIRE(score.has(Yaku::Kokushi13Wait));
  RIICHI_REQUIRE_EQ(score.yakuman_multiplier, 2);
  RIICHI_REQUIRE_EQ(score.basic_points, 16000);
  const auto mj = Scorer::score(kokushi, {}, RuleProfile::mahjax_red_4p(), context);
  RIICHI_REQUIRE(mj.has(Yaku::Kokushi13Wait));
  RIICHI_REQUIRE_EQ(mj.yakuman_multiplier, 1);
  RIICHI_REQUIRE_EQ(mj.basic_points, 8000);

  const auto three_player = RuleProfile::mahjong_soul_three_player();
  const auto payments = Scorer::payments(score, three_player, WinMethod::Tsumo,
                                         1, std::nullopt, 0, 0);
  RIICHI_REQUIRE(payments.valid);
  RIICHI_REQUIRE_EQ(payments.deltas[0], -32000);
  RIICHI_REQUIRE_EQ(payments.deltas[2], -16000);
  RIICHI_REQUIRE_EQ(payments.deltas[1], 48000);
}

RIICHI_TEST(
    scorer_gates_mahjong_soul_local_yaku_and_scores_shape_and_event_variants) {
  auto profile = RuleProfile::mahjong_soul_four_player();
  profile.enable_local_yaku = true;

  auto event_context = ScoreContext{};
  event_context.method = WinMethod::Ron;
  event_context.winning_tile = make_tile(Suit::Man, 5);
  event_context.tsubame_gaeshi = true;
  const auto tsubame =
      Scorer::score(local_event_hand(), {}, profile, event_context);
  RIICHI_REQUIRE(tsubame.valid);
  RIICHI_REQUIRE(tsubame.has(Yaku::TsubameGaeshi));

  event_context.tsubame_gaeshi = false;
  event_context.kanburi = true;
  const auto kanburi =
      Scorer::score(local_event_hand(), {}, profile, event_context);
  RIICHI_REQUIRE(kanburi.valid);
  RIICHI_REQUIRE(kanburi.has(Yaku::Kanburi));

  TileCounts sanren{};
  add(sanren, Suit::Man, 2, 3);
  add(sanren, Suit::Man, 3, 3);
  add(sanren, Suit::Man, 4, 3);
  for (const auto rank : {4, 5, 6}) {
    add(sanren, Suit::Pin, rank);
  }
  add(sanren, Suit::Sou, 5, 2);
  ScoreContext shape_context{};
  shape_context.method = WinMethod::Ron;
  shape_context.winning_tile = make_tile(Suit::Sou, 5);
  const auto sanren_score = Scorer::score(sanren, {}, profile, shape_context);
  RIICHI_REQUIRE(sanren_score.has(Yaku::Sanrenkou));

  TileCounts uumensai{};
  for (const auto rank : {1, 2, 3}) {
    add(uumensai, Suit::Man, rank);
  }
  for (const auto rank : {4, 5, 6}) {
    add(uumensai, Suit::Pin, rank);
  }
  uumensai[riichi::kEast] = 3;
  uumensai[riichi::kWhite] = 3;
  add(uumensai, Suit::Sou, 5, 2);
  const auto uumensai_score =
      Scorer::score(uumensai, {}, profile, shape_context);
  RIICHI_REQUIRE(uumensai_score.has(Yaku::Uumensai));

  TileCounts isshoku{};
  for (const auto rank : {1, 2, 3}) {
    add(isshoku, Suit::Man, rank, 3);
  }
  for (const auto rank : {4, 5, 6}) {
    add(isshoku, Suit::Pin, rank);
  }
  add(isshoku, Suit::Sou, 7, 2);
  shape_context.winning_tile = make_tile(Suit::Man, 1);
  const auto isshoku_score = Scorer::score(isshoku, {}, profile, shape_context);
  RIICHI_REQUIRE(isshoku_score.has(Yaku::IsshokuSanjun));

  riichi::MeldList open_melds{};
  RIICHI_REQUIRE(
      open_melds.push_back(riichi::Meld{.kind = riichi::MeldKind::Sequence,
                                        .tile = make_tile(Suit::Man, 1),
                                        .open = true}));
  RIICHI_REQUIRE(
      open_melds.push_back(riichi::Meld{.kind = riichi::MeldKind::Sequence,
                                        .tile = make_tile(Suit::Pin, 1),
                                        .open = true}));
  RIICHI_REQUIRE(
      open_melds.push_back(riichi::Meld{.kind = riichi::MeldKind::Sequence,
                                        .tile = make_tile(Suit::Sou, 1),
                                        .open = true}));
  RIICHI_REQUIRE(open_melds.push_back(riichi::Meld{
      .kind = riichi::MeldKind::Triplet, .tile = riichi::kEast, .open = true}));
  TileCounts naked_pair{};
  add(naked_pair, Suit::Sou, 5, 2);
  shape_context.winning_tile = make_tile(Suit::Sou, 5);
  const auto shiiaru =
      Scorer::score(naked_pair, open_melds.span(), profile, shape_context);
  RIICHI_REQUIRE(shiiaru.has(Yaku::Shiiaruraotai));

  auto wheel_context = ScoreContext{};
  wheel_context.method = WinMethod::Ron;
  wheel_context.winning_tile = make_tile(Suit::Pin, 2);
  const auto daisharin =
      Scorer::score(wheel(Suit::Pin), {}, profile, wheel_context);
  RIICHI_REQUIRE(daisharin.has(Yaku::Daisharin));
  RIICHI_REQUIRE_EQ(daisharin.yakuman_multiplier, 1U);
  wheel_context.winning_tile = make_tile(Suit::Sou, 2);
  RIICHI_REQUIRE(Scorer::score(wheel(Suit::Sou), {}, profile, wheel_context)
                     .has(Yaku::Daichikurin));
  wheel_context.winning_tile = make_tile(Suit::Man, 2);
  RIICHI_REQUIRE(Scorer::score(wheel(Suit::Man), {}, profile, wheel_context)
                     .has(Yaku::Daisuurin));

  TileCounts daichisei{};
  for (riichi::TileType type = riichi::kEast; type < riichi::kTileTypeCount;
       ++type) {
    daichisei[type] = 2;
  }
  wheel_context.winning_tile = riichi::kEast;
  const auto daichisei_score =
      Scorer::score(daichisei, {}, profile, wheel_context);
  RIICHI_REQUIRE(daichisei_score.has(Yaku::Daichisei));
  RIICHI_REQUIRE_EQ(daichisei_score.yakuman_multiplier, 2U);
  RIICHI_REQUIRE(!daichisei_score.has(Yaku::Tsuuiisou));

  auto first_draw_context = event_context;
  first_draw_context.kanburi = false;
  first_draw_context.renhou = true;
  const auto renhou =
      Scorer::score(local_event_hand(), {}, profile, first_draw_context);
  RIICHI_REQUIRE(renhou.has(Yaku::Renhou));
  RIICHI_REQUIRE_EQ(renhou.yakuman_multiplier, 1U);

  TileCounts iipin{};
  for (const auto rank : {1, 2, 3, 4, 5, 6}) {
    add(iipin, Suit::Man, rank);
  }
  for (const auto rank : {2, 3, 4}) {
    add(iipin, Suit::Pin, rank);
  }
  for (const auto rank : {7, 8, 9}) {
    add(iipin, Suit::Sou, rank);
  }
  add(iipin, Suit::Pin, 1, 2);
  auto last_tile_context = ScoreContext{};
  last_tile_context.method = WinMethod::Tsumo;
  last_tile_context.winning_tile = make_tile(Suit::Pin, 1);
  last_tile_context.haitei = true;
  const auto iipin_score = Scorer::score(iipin, {}, profile, last_tile_context);
  RIICHI_REQUIRE(iipin_score.has(Yaku::Iipinmoyue));

  auto chuupin = iipin;
  chuupin[make_tile(Suit::Pin, 1)] = 0;
  chuupin[make_tile(Suit::Pin, 9)] = 2;
  auto river_last_context = ScoreContext{};
  river_last_context.method = WinMethod::Ron;
  river_last_context.winning_tile = make_tile(Suit::Pin, 9);
  river_last_context.houtei = true;
  const auto chuupin_score =
      Scorer::score(chuupin, {}, profile, river_last_context);
  RIICHI_REQUIRE(chuupin_score.has(Yaku::Chuupinraoyui));

  auto ishi_context = last_tile_context;
  ishi_context.double_riichi = true;
  const auto ishi = Scorer::score(iipin, {}, profile, ishi_context);
  RIICHI_REQUIRE(ishi.has(Yaku::IshiNoUeNiMoSannen));
  RIICHI_REQUIRE_EQ(ishi.yakuman_multiplier, 1U);

  auto disabled = RuleProfile::mahjong_soul_four_player();
  const auto no_local_wheel =
      Scorer::score(wheel(Suit::Pin), {}, disabled, wheel_context);
  RIICHI_REQUIRE(!no_local_wheel.has(Yaku::Daisharin));
}

} // namespace
