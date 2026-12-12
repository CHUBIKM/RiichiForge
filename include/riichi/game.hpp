#pragma once

#include <array>
#include <bitset>
#include <cstdint>
#include <optional>
#include <span>

#include "riichi/scoring.hpp"
#include "riichi/wall.hpp"

namespace riichi {

inline constexpr std::uint8_t kNoPlayer = 0xFF;

enum class Phase : std::uint8_t {
  Discard,
  Reaction,
  Finished,
};

enum class PendingKind : std::uint8_t {
  None,
  Discard,
  Kita,
  AddedKan,
  ClosedKan,
};

enum class DrawSource : std::uint8_t {
  None,
  LiveWall,
  Rinshan,
};

enum class EndReason : std::uint8_t {
  None,
  Tsumo,
  Ron,
  ExhaustiveDraw,
  NagashiMangan,
  NineTerminals,
  FourWinds,
  FourRiichi,
  FourKans,
  TripleRon,
};

enum class TurnActionKind : std::uint8_t {
  Discard,
  RiichiDiscard,
  Tsumo,
  ClosedKan,
  AddedKan,
  Kita,
  NineTerminals,
};

struct TurnAction {
  TurnActionKind kind = TurnActionKind::Discard;
  Tile tile{};

  [[nodiscard]] constexpr bool
  operator==(const TurnAction &) const noexcept = default;
};

enum class ReactionKind : std::uint8_t {
  Pass,
  Ron,
  Chi,
  Pon,
  OpenKan,
};

struct Reaction {
  std::uint8_t player = kNoPlayer;
  ReactionKind kind = ReactionKind::Pass;
  TileType chi_start = kInvalidTile;
  bool use_red = false;

  [[nodiscard]] constexpr bool
  operator==(const Reaction &) const noexcept = default;
};

struct Discard {
  Tile tile{};
  bool riichi_declaration = false;
  bool called = false;
};

using TurnActionList = FixedVector<TurnAction, 48>;
using ReactionList = FixedVector<Reaction, 12>;
using DiscardList = FixedVector<Discard, 30>;

struct PlayerState {
  FixedVector<Tile, 18> concealed{};
  MeldList melds{};
  DiscardList river{};
  std::int32_t points = 0;
  std::uint8_t kita_count = 0;
  bool riichi = false;
  bool double_riichi = false;
  bool ippatsu_active = false;
  bool temporary_furiten = false;
  bool riichi_furiten = false;
  std::uint8_t pao_from = kNoPlayer;
  bool nagashi_eligible = true;
};

struct HandResult {
  EndReason reason = EndReason::None;
  FixedVector<std::uint8_t, 3> winners{};
  std::uint8_t loser = kNoPlayer;
  std::array<std::int32_t, 4> point_deltas{};
  // Revealed win scoring; zero for seats without an ordinary Ron/Tsumo win.
  std::array<std::uint8_t, 4> win_han{};
  std::array<std::uint8_t, 4> win_yakuman{};
  bool dealer_continues = false;
};

class Game {
public:
  // An invalid profile produces an inactive Finished game (EndReason::None).
  explicit Game(RuleProfile profile) noexcept;

  void reset_match(std::uint64_t seed, std::uint8_t dealer = 0,
                   TileType round_wind = kEast) noexcept;
  void start_hand(std::uint64_t seed, std::uint8_t dealer,
                  TileType round_wind) noexcept;
  [[nodiscard]] bool start_next_hand(std::uint64_t seed) noexcept;
  [[nodiscard]] bool start_next_hand(std::uint64_t seed, std::uint8_t dealer,
                                     TileType round_wind) noexcept;
  void award_remaining_riichi_sticks(std::uint8_t player) noexcept;

  [[nodiscard]] const RuleProfile &profile() const noexcept { return profile_; }
  [[nodiscard]] Phase phase() const noexcept { return phase_; }
  [[nodiscard]] std::uint8_t current_player() const noexcept {
    return current_player_;
  }
  [[nodiscard]] std::uint8_t dealer() const noexcept { return dealer_; }
  [[nodiscard]] TileType round_wind() const noexcept { return round_wind_; }
  [[nodiscard]] std::uint8_t honba() const noexcept { return honba_; }
  [[nodiscard]] std::uint8_t riichi_sticks() const noexcept {
    return riichi_sticks_;
  }
  [[nodiscard]] DrawSource draw_source() const noexcept {
    return current_draw_source_;
  }
  [[nodiscard]] const Wall &wall() const noexcept { return wall_; }
  [[nodiscard]] const PlayerState &player(std::uint8_t index) const noexcept {
    return players_[index];
  }
  [[nodiscard]] const HandResult &result() const noexcept { return result_; }
  [[nodiscard]] bool declaring_riichi() const noexcept { return pending_.declaring; }
  [[nodiscard]] std::optional<Tile> pending_tile() const noexcept;
  [[nodiscard]] PendingKind pending_kind() const noexcept {
    return phase_ == Phase::Reaction ? pending_.kind : PendingKind::None;
  }
  [[nodiscard]] bool is_kuikae_discard_forbidden(TileType type) const noexcept;

  [[nodiscard]] TurnActionList legal_turn_actions() const noexcept;
  [[nodiscard]] ReactionList
  legal_reactions(std::uint8_t player) const noexcept;
  [[nodiscard]] bool apply_turn_action(std::uint8_t player,
                                       const TurnAction &action) noexcept;
  [[nodiscard]] bool
  resolve_reactions(std::span<const Reaction> reactions) noexcept;

private:
#if defined(__CUDACC_RTC__) || defined(RIICHI_BENCHMARK_REPLAY)
  friend struct WallReplay;
#endif
  struct PendingEvent {
    PendingKind kind = PendingKind::None;
    std::uint8_t source = kNoPlayer;
    Tile tile{};
    std::uint8_t meld_index = kNoPlayer;
    bool last_live_tile = false;
    bool from_kan_replacement = false;
    bool declaring = false;
  };

  [[nodiscard]] bool has_turn_action(const TurnAction &action) const noexcept;
  [[nodiscard]] std::bitset<kTileTypeCount> kuikae_for_call(
      TileType called, TileType chi_start = kInvalidTile) const noexcept;
  [[nodiscard]] bool call_leaves_discard(std::uint8_t player, TileType called,
                                         TileType chi_start = kInvalidTile) const noexcept;
  [[nodiscard]] bool has_reaction(std::uint8_t player,
                                  const Reaction &reaction) const noexcept;
  [[nodiscard]] TileCounts concealed_counts(std::uint8_t player) const noexcept;
  [[nodiscard]] std::uint8_t red_count(std::uint8_t player) const noexcept;
  [[nodiscard]] TileType seat_wind(std::uint8_t player) const noexcept;
  [[nodiscard]] std::uint8_t next_player(std::uint8_t player) const noexcept;
  [[nodiscard]] bool can_declare_riichi_after_discard(std::uint8_t player,
                                                      Tile tile) const noexcept;
  [[nodiscard]] bool can_closed_kan(std::uint8_t player,
                                    TileType type) const noexcept;
  [[nodiscard]] bool can_added_kan(std::uint8_t player,
                                   Tile tile) const noexcept;
  [[nodiscard]] bool
  can_declare_nine_terminals(std::uint8_t player) const noexcept;
  [[nodiscard]] bool is_permanent_furiten(std::uint8_t player) const noexcept;
  [[nodiscard]] bool completes_hand(std::uint8_t player,
                                    Tile tile) const noexcept;
  [[nodiscard]] ScoreResult score_tsumo(std::uint8_t player) const noexcept;
  [[nodiscard]] ScoreResult score_ron(std::uint8_t player, Tile tile,
                                      bool chankan, bool houtei) const noexcept;
  [[nodiscard]] ScoreContext
  make_score_context(std::uint8_t player, WinMethod method,
                     TileType winning_tile, std::uint8_t extra_red,
                     bool chankan, bool houtei) const noexcept;

  [[nodiscard]] bool remove_exact_tile(PlayerState &player, Tile tile) noexcept;
  [[nodiscard]] std::uint8_t remove_tiles_of_type(PlayerState &player,
                                                  TileType type,
                                                  std::uint8_t amount,
                                                  bool red_first = false) noexcept;
  [[nodiscard]] bool has_tile_type(const PlayerState &player, TileType type,
                                   std::uint8_t amount) const noexcept;
  [[nodiscard]] std::uint8_t count_tile_type(const PlayerState &player,
                                             TileType type) const noexcept;
  [[nodiscard]] bool add_tile(PlayerState &player, Tile tile) noexcept;
  [[nodiscard]] bool draw_live_for(std::uint8_t player) noexcept;
  [[nodiscard]] bool draw_replacement_for(std::uint8_t player,
                                          bool from_kan) noexcept;
  void clear_all_ippatsu() noexcept;
  void apply_delta(std::uint8_t player, std::int32_t delta) noexcept;
  void create_discard(std::uint8_t player, Tile tile, bool riichi) noexcept;
  void begin_closed_kan(std::uint8_t player, TileType type) noexcept;
  void begin_added_kan(std::uint8_t player, Tile tile,
                       std::uint8_t meld_index) noexcept;
  void begin_kita(std::uint8_t player) noexcept;
  void finalize_closed_kan() noexcept;
  void finalize_added_kan() noexcept;
  void finalize_kita() noexcept;
  void record_pao(std::uint8_t player) noexcept;
  void claim_pon(const Reaction &reaction) noexcept;
  void claim_chi(const Reaction &reaction) noexcept;
  void claim_open_kan(const Reaction &reaction) noexcept;
  void mark_pending_discard_called() noexcept;
  void resolve_no_claim() noexcept;
  void finish_tsumo(std::uint8_t player, const ScoreResult &score) noexcept;
  void finish_ron(std::span<const std::uint8_t> winners) noexcept;
  void finish_exhaustive_draw() noexcept;
  void finish_abortive(EndReason reason) noexcept;
  void finish_nagashi_mangan(std::span<const std::uint8_t> winners) noexcept;
  void maybe_finish_abortive_after_discard() noexcept;
  [[nodiscard]] bool all_rivers_no_calls() const noexcept;
  [[nodiscard]] bool response_can_ron(std::uint8_t player) const noexcept;
  void mark_missed_wins(std::span<const Reaction> selected) noexcept;

  RuleProfile profile_{};
  Wall wall_{};
  std::array<PlayerState, 4> players_{};
  Phase phase_ = Phase::Finished;
  std::uint8_t current_player_ = 0;
  std::uint8_t dealer_ = 0;
  std::uint8_t initial_dealer_ = 0;
  TileType round_wind_ = kEast;
  std::uint8_t honba_ = 0;
  std::uint8_t riichi_sticks_ = 0;
  DrawSource current_draw_source_ = DrawSource::None;
  Tile current_draw_tile_{};
  bool current_draw_is_last_live_ = false;
  bool current_draw_from_kan_replacement_ = false;
  std::bitset<kTileTypeCount> kuikae_forbidden_{};
  bool any_call_made_ = false;
  bool reveal_dora_after_discard_ = false;
  std::uint8_t total_kans_ = 0;
  std::array<std::uint8_t, 4> kans_by_player_{};
  PendingEvent pending_{};
  HandResult result_{};
};

} // namespace riichi
