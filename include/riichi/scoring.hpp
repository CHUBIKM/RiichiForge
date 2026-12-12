#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "riichi/hand.hpp"

namespace riichi {

enum class WinMethod : std::uint8_t {
  Ron,
  Tsumo,
};

enum class Limit : std::uint8_t {
  None,
  Mangan,
  Haneman,
  Baiman,
  Sanbaiman,
  Yakuman,
};

enum class Yaku : std::uint8_t {
  Riichi,
  DoubleRiichi,
  Ippatsu,
  MenzenTsumo,
  Pinfu,
  Tanyao,
  Iipeikou,
  SeatWind,
  RoundWind,
  WhiteDragon,
  GreenDragon,
  RedDragon,
  Haitei,
  Houtei,
  RinshanKaihou,
  Chankan,
  SanshokuDoujun,
  Ittsu,
  Chanta,
  Chiitoitsu,
  Toitoi,
  Sanankou,
  SanshokuDoukou,
  Sankantsu,
  Honroutou,
  Shousangen,
  Honitsu,
  Junchan,
  Ryanpeikou,
  Chinitsu,
  Dora,
  UraDora,
  AkaDora,
  Kita,
  TsubameGaeshi,
  Kanburi,
  Shiiaruraotai,
  Uumensai,
  Sanrenkou,
  IsshokuSanjun,
  Iipinmoyue,
  Chuupinraoyui,
  Renhou,
  Daisharin,
  Daichikurin,
  Daisuurin,
  IshiNoUeNiMoSannen,
  Daichisei,
  KokushiMusou,
  Kokushi13Wait,
  Suuankou,
  SuuankouTanki,
  Daisangen,
  Shousuushi,
  Daisuushi,
  Tsuuiisou,
  Chinroutou,
  Ryuuiisou,
  ChuurenPoutou,
  JunseiChuurenPoutou,
  Suukantsu,
  Tenhou,
  Chiihou,
};

struct YakuValue {
  Yaku yaku = Yaku::Riichi;
  std::uint8_t han = 0;
  std::uint8_t yakuman_multiplier = 0;
};

using YakuList = FixedVector<YakuValue, 32>;

struct ScoreContext {
  WinMethod method = WinMethod::Ron;
  TileType winning_tile = kInvalidTile;
  TileType seat_wind = kEast;
  TileType round_wind = kEast;
  bool riichi = false;
  bool double_riichi = false;
  bool ippatsu = false;
  bool rinshan = false;
  bool chankan = false;
  bool haitei = false;
  bool houtei = false;
  bool tenhou = false;
  bool chiihou = false;
  bool renhou = false;
  bool tsubame_gaeshi = false;
  bool kanburi = false;
  std::array<TileType, 5> dora_indicators{};
  std::uint8_t dora_indicator_count = 0;
  std::array<TileType, 5> ura_dora_indicators{};
  std::uint8_t ura_dora_indicator_count = 0;
  std::uint8_t aka_dora_count = 0;
  std::uint8_t kita_count = 0;
};

struct ScoreResult {
  bool valid = false;
  std::uint8_t han = 0;
  std::uint8_t yaku_han = 0;
  std::uint16_t fu = 0;
  std::uint8_t yakuman_multiplier = 0;
  std::int32_t basic_points = 0;
  Limit limit = Limit::None;
  YakuList yaku{};

  [[nodiscard]] bool has(Yaku target) const noexcept;
};

struct PaymentResult {
  bool valid = false;
  std::array<std::int32_t, 4> deltas{};
};

class Scorer {
public:
  [[nodiscard]] static ScoreResult score(const TileCounts &concealed,
                                         std::span<const Meld> melds,
                                         const RuleProfile &profile,
                                         const ScoreContext &context) noexcept;

  [[nodiscard]] static PaymentResult
  payments(const ScoreResult &score, const RuleProfile &profile,
           WinMethod method, std::uint8_t winner,
           std::optional<std::uint8_t> loser, std::uint8_t dealer,
           std::uint8_t honba) noexcept;

  [[nodiscard]] static std::int32_t round_up_100(std::int32_t value) noexcept;
};

} // namespace riichi
