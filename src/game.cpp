#include "riichi/game.hpp"

#include <algorithm>

namespace riichi {

namespace {

[[nodiscard]] bool contains_action(const TurnActionList &actions,
                                   const TurnAction &target) noexcept {
  return std::any_of(
      actions.begin(), actions.end(),
      [&target](const TurnAction &action) { return action == target; });
}

[[nodiscard]] bool contains_reaction(const ReactionList &actions,
                                     const Reaction &target) noexcept {
  return std::any_of(
      actions.begin(), actions.end(),
      [&target](const Reaction &action) { return action == target; });
}

[[nodiscard]] bool is_terminal_or_honor_tile(Tile tile) noexcept {
  return tile.valid() && is_terminal_or_honor(tile.type);
}

} // namespace

Game::Game(RuleProfile profile) noexcept : profile_(profile) {
  reset_match(0, 0, kEast);
}

void Game::reset_match(std::uint64_t seed, std::uint8_t dealer,
                       TileType round_wind) noexcept {
  if (!profile_.is_valid()) {
    players_ = {};
    honba_ = 0;
    riichi_sticks_ = 0;
    start_hand(seed, dealer, round_wind);
    return;
  }
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    players_[player] = PlayerState{};
    players_[player].points = profile_.starting_points;
  }
  for (std::uint8_t player = profile_.player_count; player < players_.size();
       ++player) {
    players_[player] = PlayerState{};
  }
  honba_ = 0;
  riichi_sticks_ = 0;
  initial_dealer_ = dealer < profile_.player_count ? dealer : 0;
  start_hand(seed, dealer, round_wind);
}

RIICHI_DEVICE_CALL void Game::start_hand(std::uint64_t seed, std::uint8_t dealer,
                      TileType round_wind) noexcept {
  if (!profile_.is_valid()) {
    wall_.reset(profile_, seed);
    phase_ = Phase::Finished;
    pending_ = {};
    result_ = {};
    current_draw_source_ = DrawSource::None;
    current_draw_tile_ = {};
    return;
  }
  if (dealer >= profile_.player_count) {
    dealer = 0;
  }
  if (!is_wind(round_wind)) {
    round_wind = kEast;
  }

  std::array<std::int32_t, 4> points{};
  std::int64_t point_total = 0;
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    points[player] = players_[player].points;
    point_total += points[player];
  }
  if (point_total == 0) {
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      points[player] = profile_.starting_points;
    }
  }

  for (auto &state : players_) {
    state = PlayerState{};
  }
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    players_[player].points = points[player];
  }

  dealer_ = dealer;
  round_wind_ = round_wind;
  wall_.reset(profile_, seed);
  phase_ = Phase::Discard;
  current_player_ = dealer_;
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  kuikae_forbidden_.reset();
  any_call_made_ = false;
  reveal_dora_after_discard_ = false;
  total_kans_ = 0;
  kans_by_player_.fill(0);
  pending_ = PendingEvent{};
  result_ = HandResult{};

  for (std::uint8_t draw = 0; draw < 13; ++draw) {
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      const auto tile = wall_.draw_live();
      if (tile.has_value()) {
        static_cast<void>(add_tile(players_[player], *tile));
      }
    }
  }
  static_cast<void>(draw_live_for(dealer_));
}

bool Game::start_next_hand(std::uint64_t seed) noexcept {
  if (!profile_.is_valid() || phase_ != Phase::Finished) {
    return false;
  }
  if (profile_.immediate_tobi) {
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      if (players_[player].points < 0) {
        return false;
      }
    }
  }
  auto next_dealer = dealer_;
  auto next_round_wind = round_wind_;
  if (!result_.dealer_continues) {
    next_dealer = next_player(dealer_);
    if (next_dealer == initial_dealer_) {
      next_round_wind = round_wind_ == kNorth
                            ? kEast
                            : static_cast<TileType>(round_wind_ + 1);
    }
  }
  return start_next_hand(seed, next_dealer, next_round_wind);
}

bool Game::start_next_hand(std::uint64_t seed, std::uint8_t dealer,
                           TileType round_wind) noexcept {
  if (!profile_.is_valid() || phase_ != Phase::Finished) {
    return false;
  }
  if (profile_.immediate_tobi) {
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      if (players_[player].points < 0) {
        return false;
      }
    }
  }
  if (result_.dealer_continues || result_.reason == EndReason::ExhaustiveDraw ||
      (profile_.mahjax && result_.reason == EndReason::NagashiMangan)) {
    ++honba_;
  } else {
    honba_ = 0;
  }
  start_hand(seed, dealer, round_wind);
  return true;
}

void Game::award_remaining_riichi_sticks(std::uint8_t player) noexcept {
  if (player >= players_.size() || player >= profile_.player_count || riichi_sticks_ == 0) {
    return;
  }
  players_[player].points += static_cast<std::int32_t>(riichi_sticks_) * 1000;
  riichi_sticks_ = 0;
}

std::optional<Tile> Game::pending_tile() const noexcept {
  if (pending_.kind == PendingKind::None) {
    return std::nullopt;
  }
  return pending_.tile;
}

bool Game::is_kuikae_discard_forbidden(TileType type) const noexcept {
  return type < kTileTypeCount && kuikae_forbidden_.test(type);
}

RIICHI_DEVICE_CALL TurnActionList Game::legal_turn_actions() const noexcept {
  TurnActionList actions;
  if (phase_ != Phase::Discard || current_player_ >= profile_.player_count) {
    return actions;
  }

  const auto &state = players_[current_player_];
  if (current_draw_source_ != DrawSource::None &&
      score_tsumo(current_player_).valid) {
    static_cast<void>(actions.push_back(
        TurnAction{.kind = TurnActionKind::Tsumo, .tile = current_draw_tile_}));
  }

  const auto inventory = concealed_counts(current_player_);
  // Removing a tile cannot lower structural shanten. Avoid a full wait
  // enumeration per candidate for hands that cannot reach tenpai this turn.
  // Always use the original inventory-sensitive wait check before offering riichi.
  const bool maybe_riichi =
      !state.riichi && state.points >= 1000 &&
      wall_.live_tiles_remaining() >= profile_.min_live_tiles_for_riichi &&
      hand_is_closed(state.melds.span()) &&
      HandAnalyzer::shanten(inventory, state.melds.span(), profile_) <= 0;

  if (current_draw_source_ != DrawSource::None && total_kans_ < 4) {
    for (TileType type = 0; type < kTileTypeCount; ++type) {
      if (inventory[type] == 4 && can_closed_kan(current_player_, type)) {
        static_cast<void>(actions.push_back(TurnAction{
            .kind = TurnActionKind::ClosedKan, .tile = Tile{.type = type}}));
      }
    }
    for (std::uint8_t index = 0; index < state.concealed.size(); ++index) {
      const auto tile = state.concealed[index];
      const bool already_added = std::any_of(
          actions.begin(), actions.end(), [&tile](const TurnAction &action) {
            return action.kind == TurnActionKind::AddedKan &&
                   action.tile == tile;
          });
      if (!already_added && can_added_kan(current_player_, tile)) {
        static_cast<void>(actions.push_back(
            TurnAction{.kind = TurnActionKind::AddedKan, .tile = tile}));
      }
    }
  }

  if (profile_.allow_kita && current_draw_source_ != DrawSource::None &&
      wall_.can_draw_replacement() &&
      has_tile_type(state, kNorth, 1)) {
    static_cast<void>(actions.push_back(TurnAction{
        .kind = TurnActionKind::Kita, .tile = Tile{.type = kNorth}}));
  }
  if (can_declare_nine_terminals(current_player_)) {
    static_cast<void>(
        actions.push_back(TurnAction{.kind = TurnActionKind::NineTerminals}));
  }

  for (std::uint8_t index = 0; index < state.concealed.size(); ++index) {
    const auto tile = state.concealed[index];
    if (profile_.prohibit_kuikae && current_draw_source_ == DrawSource::None &&
        is_kuikae_discard_forbidden(tile.type)) {
      continue;
    }
    const bool already_added = std::any_of(
        actions.begin(), actions.end(), [&tile](const TurnAction &action) {
          return action.kind == TurnActionKind::Discard && action.tile == tile;
        });
    if (already_added) {
      continue;
    }
    if (state.riichi && tile != current_draw_tile_) {
      continue;
    }
    static_cast<void>(actions.push_back(
        TurnAction{.kind = TurnActionKind::Discard, .tile = tile}));
    if (maybe_riichi &&
        can_declare_riichi_after_discard(current_player_, tile)) {
      static_cast<void>(actions.push_back(
          TurnAction{.kind = TurnActionKind::RiichiDiscard, .tile = tile}));
    }
  }
  return actions;
}

std::bitset<kTileTypeCount> Game::kuikae_for_call(TileType called, TileType chi_start) const noexcept {
  std::bitset<kTileTypeCount> forbidden;
  if (!profile_.prohibit_kuikae) { return forbidden; }
  forbidden.set(called);
  if (chi_start != kInvalidTile) {
    if (called == chi_start + 2 && rank_of(chi_start) > 1) {
      forbidden.set(static_cast<TileType>(chi_start - 1));
    }
    if (called == chi_start && rank_of(chi_start) < 7) {
      forbidden.set(static_cast<TileType>(chi_start + 3));
    }
  }
  return forbidden;
}

bool Game::call_leaves_discard(std::uint8_t player, TileType called, TileType chi_start) const noexcept {
  auto remaining = concealed_counts(player);
  if (chi_start == kInvalidTile) {
    if (remaining[called] < 2) { return false; }
    remaining[called] -= 2;
  } else {
    for (TileType offset = 0; offset < 3; ++offset) {
      const auto tile = static_cast<TileType>(chi_start + offset);
      if (tile != called) {
        if (!remaining[tile]) { return false; }
        --remaining[tile];
      }
    }
  }
  const auto forbidden = kuikae_for_call(called,chi_start);
  for (TileType tile = 0; tile < kTileTypeCount; ++tile) {
    if (remaining[tile] && !forbidden.test(tile)) { return true; }
  }
  return false;
}

RIICHI_DEVICE_CALL ReactionList Game::legal_reactions(std::uint8_t player) const noexcept {
  ReactionList actions;
  if (phase_ != Phase::Reaction || pending_.kind == PendingKind::None ||
      player >= profile_.player_count || player == pending_.source) {
    return actions;
  }

  static_cast<void>(actions.push_back(
      Reaction{.player = player, .kind = ReactionKind::Pass}));
  if (response_can_ron(player)) {
    static_cast<void>(actions.push_back(
        Reaction{.player = player, .kind = ReactionKind::Ron}));
  }
  if (pending_.kind != PendingKind::Discard || players_[player].riichi ||
      wall_.live_tiles_remaining() == 0) {
    return actions;
  }

  const auto &state = players_[player];
  const auto tile = pending_.tile.type;
  // Only a split four-kan draw closes calls. The owner of four kans
  // need not be the player discarding on later turns.
  if (profile_.mahjax && total_kans_ == 4 &&
      std::none_of(kans_by_player_.begin(), kans_by_player_.end(),
                   [](std::uint8_t count) { return count == 4; })) {
    return actions;
  }
  // In red_4p both ways of making a meld may be legal. Only a five in
  // the caller's hand counts towards the red choice.
  auto add_call = [&](ReactionKind kind, TileType start, TileType five, int needed) {
    const bool red = profile_.mahjax && five < kTileTypeCount &&
        std::any_of(state.concealed.begin(), state.concealed.end(),
                    [five](Tile t) { return t.red && t.type == five; });
    if (!red || count_tile_type(state, five) > needed)
      static_cast<void>(actions.push_back(Reaction{player, kind, start, false}));
    if (red)
      static_cast<void>(actions.push_back(Reaction{player, kind, start, true}));
  };
  if (wall_.can_draw_replacement() && total_kans_ < 4 &&
      has_tile_type(state, tile, 3)) {
    static_cast<void>(actions.push_back(
        Reaction{.player = player, .kind = ReactionKind::OpenKan}));
  }
  if (has_tile_type(state, tile, 2) && call_leaves_discard(player,tile)) {
    add_call(ReactionKind::Pon, kInvalidTile, tile, 2);
  }
  if (!profile_.allow_chi || player != next_player(pending_.source) ||
      !is_suited(tile)) {
    return actions;
  }

  const auto rank = rank_of(tile);
  for (int offset = -2; offset <= 0; ++offset) {
    const auto start_rank = static_cast<int>(rank) + offset;
    if (start_rank < 1 || start_rank > 7) {
      continue;
    }
    const auto start =
        make_tile(suit_of(tile), static_cast<std::uint8_t>(start_rank));
    if (!profile_.sequence_allowed(start)) {
      continue;
    }
    bool available = true;
    for (std::uint8_t sequence_offset = 0; sequence_offset < 3;
         ++sequence_offset) {
      const auto required = static_cast<TileType>(start + sequence_offset);
      if (required != tile && !has_tile_type(state, required, 1)) {
        available = false;
        break;
      }
    }
    if (available && call_leaves_discard(player,tile,start)) {
      const auto five = make_tile(suit_of(tile), 5);
      add_call(ReactionKind::Chi, start,
               five != tile && five >= start && five <= start + 2 ? five : kInvalidTile, 1);
    }
  }
  return actions;
}

RIICHI_DEVICE_CALL bool Game::apply_turn_action(std::uint8_t player,
                             const TurnAction &action) noexcept {
  if (player != current_player_ || phase_ != Phase::Discard ||
      !has_turn_action(action)) {
    return false;
  }

  switch (action.kind) {
  case TurnActionKind::Discard:
    create_discard(player, action.tile, false);
    return true;
  case TurnActionKind::RiichiDiscard:
    create_discard(player, action.tile, true);
    return true;
  case TurnActionKind::Tsumo:
    finish_tsumo(player, score_tsumo(player));
    return true;
  case TurnActionKind::ClosedKan:
    begin_closed_kan(player, action.tile.type);
    return true;
  case TurnActionKind::AddedKan: {
    const auto &melds = players_[player].melds;
    for (std::uint8_t index = 0; index < melds.size(); ++index) {
      if (melds[index].kind == MeldKind::Triplet && melds[index].open &&
          melds[index].tile == action.tile.type) {
        begin_added_kan(player, action.tile, index);
        return true;
      }
    }
    return false;
  }
  case TurnActionKind::Kita:
    begin_kita(player);
    return true;
  case TurnActionKind::NineTerminals:
    finish_abortive(EndReason::NineTerminals);
    return true;
  }
  return false;
}

RIICHI_DEVICE_CALL bool Game::resolve_reactions(std::span<const Reaction> reactions) noexcept {
  if (phase_ != Phase::Reaction || pending_.kind == PendingKind::None ||
      reactions.size() >= profile_.player_count) {
    return false;
  }

  std::array<Reaction, 4> selected{};
  std::array<bool, 4> submitted{};
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    selected[player] = Reaction{.player = player, .kind = ReactionKind::Pass};
  }
  for (const auto &reaction : reactions) {
    if (reaction.player >= profile_.player_count ||
        reaction.player == pending_.source || submitted[reaction.player] ||
        !has_reaction(reaction.player, reaction)) {
      return false;
    }
    selected[reaction.player] = reaction;
    submitted[reaction.player] = true;
  }

  FixedVector<std::uint8_t, 3> ron_winners;
  for (std::uint8_t i = 0; i < profile_.player_count; ++i) {
    const auto player = profile_.mahjax
        ? static_cast<std::uint8_t>((pending_.source + i + 1) % profile_.player_count) : i;
    if (selected[player].kind == ReactionKind::Ron) {
      static_cast<void>(ron_winners.push_back(player));
    }
  }
  if (!ron_winners.empty()) {
    if (ron_winners.size() == 3 && !profile_.allow_triple_ron) {
      finish_abortive(EndReason::TripleRon);
      return true;
    }
    if (ron_winners.size() > 1 && !profile_.allow_double_ron) {
      FixedVector<std::uint8_t, 3> nearest;
      for (std::uint8_t distance = 1; distance < profile_.player_count;
           ++distance) {
        const auto player = static_cast<std::uint8_t>(
            (pending_.source + distance) % profile_.player_count);
        if (selected[player].kind == ReactionKind::Ron) {
          static_cast<void>(nearest.push_back(player));
          break;
        }
      }
      finish_ron(nearest.span());
    } else {
      finish_ron(ron_winners.span());
    }
    return true;
  }

  if (pending_.declaring) {
    auto &state = players_[pending_.source];
    state.riichi = true;
    state.double_riichi = !any_call_made_ && state.river.size() == 1;
    state.ippatsu_active = true;
    apply_delta(pending_.source, -1000);
    ++riichi_sticks_;
    pending_.declaring = false;
  }
  mark_missed_wins(
      std::span<const Reaction>{selected.data(), profile_.player_count});

  Reaction chosen{};
  bool found = false;
  for (std::uint8_t distance = 1; distance < profile_.player_count && !found;
       ++distance) {
    const auto player = static_cast<std::uint8_t>((pending_.source + distance) %
                                                  profile_.player_count);
    if (selected[player].kind == ReactionKind::Pon ||
        selected[player].kind == ReactionKind::OpenKan) {
      chosen = selected[player];
      found = true;
    }
  }
  if (!found) {
    for (std::uint8_t distance = 1; distance < profile_.player_count;
         ++distance) {
      const auto player = static_cast<std::uint8_t>(
          (pending_.source + distance) % profile_.player_count);
      if (selected[player].kind == ReactionKind::Chi) {
        chosen = selected[player];
        found = true;
        break;
      }
    }
  }
  if (!found) {
    resolve_no_claim();
    return true;
  }

  if (profile_.mahjax)
    players_[chosen.player].temporary_furiten = false;
  switch (chosen.kind) {
  case ReactionKind::Pon:
    claim_pon(chosen);
    break;
  case ReactionKind::OpenKan:
    claim_open_kan(chosen);
    break;
  case ReactionKind::Chi:
    claim_chi(chosen);
    break;
  default:
    return false;
  }
  return true;
}

bool Game::has_turn_action(const TurnAction &action) const noexcept {
  // apply_turn_action has already validated phase and seat. A plain
  // discard needs no scan of unrelated win, riichi or kan candidates.
  if (action.kind == TurnActionKind::Discard) {
    const auto& state = players_[current_player_];
    if (!action.tile.valid() || (state.riichi && action.tile != current_draw_tile_) ||
        (profile_.prohibit_kuikae && current_draw_source_ == DrawSource::None &&
         is_kuikae_discard_forbidden(action.tile.type))) {
      return false;
    }
    return std::find(state.concealed.begin(), state.concealed.end(), action.tile) != state.concealed.end();
  }
  return contains_action(legal_turn_actions(), action);
}

bool Game::has_reaction(std::uint8_t player,
                        const Reaction &reaction) const noexcept {
  // Every eligible responder can submit the canonical pass. Preserve
  // equality on the unused chi_start field, including malformed input.
  if (reaction.kind == ReactionKind::Pass) {
    return !reaction.use_red && reaction.player == player && reaction.chi_start == kInvalidTile &&
           phase_ == Phase::Reaction && pending_.kind != PendingKind::None &&
           player < profile_.player_count && player != pending_.source;
  }
  return contains_reaction(legal_reactions(player), reaction);
}

TileCounts Game::concealed_counts(std::uint8_t player) const noexcept {
  return tile_counts(players_[player].concealed.span());
}

std::uint8_t Game::red_count(std::uint8_t player) const noexcept {
  std::uint8_t count = 0;
  for (const auto tile : players_[player].concealed) {
    count = static_cast<std::uint8_t>(count + (tile.red ? 1 : 0));
  }
  for (const auto &meld : players_[player].melds) {
    count = static_cast<std::uint8_t>(count + meld.red_count);
  }
  return count;
}

TileType Game::seat_wind(std::uint8_t player) const noexcept {
  const auto offset = static_cast<std::uint8_t>(
      (player + profile_.player_count - dealer_) % profile_.player_count);
  return static_cast<TileType>(kEast + offset);
}

std::uint8_t Game::next_player(std::uint8_t player) const noexcept {
  return static_cast<std::uint8_t>((player + 1) % profile_.player_count);
}

RIICHI_DEVICE_CALL bool Game::can_declare_riichi_after_discard(std::uint8_t player,
                                            Tile tile) const noexcept {
  const auto &state = players_[player];
  if (state.riichi || !hand_is_closed(state.melds.span()) ||
      state.points < 1000 ||
      wall_.live_tiles_remaining() < profile_.min_live_tiles_for_riichi) {
    return false;
  }
  auto counts = concealed_counts(player);
  if (tile.type >= kTileTypeCount || counts[tile.type] == 0) {
    return false;
  }
  --counts[tile.type];
  return HandAnalyzer::is_tenpai(counts, state.melds.span(), profile_);
}

bool Game::can_closed_kan(std::uint8_t player, TileType type) const noexcept {
  const auto &state = players_[player];
  if (current_draw_source_ == DrawSource::None || type >= kTileTypeCount ||
      total_kans_ >= 4 || !wall_.can_draw_replacement() ||
      count_tile_type(state, type) != 4) {
    return false;
  }
  if (!state.riichi) {
    return true;
  }
  if (current_draw_tile_.type != type) {
    return false;
  }

  auto before = concealed_counts(player);
  --before[type];
  const auto before_waits =
      HandAnalyzer::winning_tiles(before, state.melds.span(), profile_);
  auto after = concealed_counts(player);
  after[type] = static_cast<std::uint8_t>(after[type] - 4);
  auto after_melds = state.melds;
  if (!after_melds.push_back(
          Meld{.kind = MeldKind::Quad, .tile = type, .open = false})) {
    return false;
  }
  return before_waits ==
         HandAnalyzer::winning_tiles(after, after_melds.span(), profile_);
}

bool Game::can_added_kan(std::uint8_t player, Tile tile) const noexcept {
  const auto &state = players_[player];
  if (current_draw_source_ == DrawSource::None || state.riichi ||
      total_kans_ >= 4 || !wall_.can_draw_replacement() || !tile.valid()) {
    return false;
  }
  if (std::none_of(state.melds.begin(), state.melds.end(),
                   [tile](const Meld &meld) {
                     return meld.kind == MeldKind::Triplet && meld.open &&
                            meld.tile == tile.type;
                   })) {
    return false;
  }
  return std::any_of(state.concealed.begin(), state.concealed.end(),
                     [tile](Tile held) { return held == tile; });
}

bool Game::can_declare_nine_terminals(std::uint8_t player) const noexcept {
  const auto &state = players_[player];
  if (!profile_.abortive_nine_terminals ||
      current_draw_source_ != DrawSource::LiveWall || any_call_made_ ||
      !state.river.empty()) {
    return false;
  }
  std::array<bool, kTileTypeCount> seen{};
  std::uint8_t distinct = 0;
  for (const auto tile : state.concealed) {
    if (is_terminal_or_honor(tile.type) && !seen[tile.type]) {
      seen[tile.type] = true;
      ++distinct;
    }
  }
  return distinct >= 9;
}

bool Game::is_permanent_furiten(std::uint8_t player) const noexcept {
  const auto waits = HandAnalyzer::winning_tiles(
      concealed_counts(player), players_[player].melds.span(), profile_);
  for (const auto &discard : players_[player].river) {
    if (discard.tile.valid() && waits.test(discard.tile.type)) {
      return true;
    }
  }
  return false;
}

bool Game::completes_hand(std::uint8_t player, Tile tile) const noexcept {
  if (!tile.valid()) {
    return false;
  }
  auto counts = concealed_counts(player);
  ++counts[tile.type];
#ifdef __CUDACC_RTC__
  // The pending tile and this player's tiles are disjoint subsets of the
  // same validated physical wall. Avoid rescanning the entire meld inventory.
  return device_agari(counts, players_[player].melds.size());
#else
  return HandAnalyzer::is_agari(counts, players_[player].melds.span(),
                                profile_);
#endif
}

ScoreResult Game::score_tsumo(std::uint8_t player) const noexcept {
  if (current_draw_source_ == DrawSource::None || !current_draw_tile_.valid()) {
    return {};
  }
#ifdef __CUDACC_RTC__
  if (!device_agari(concealed_counts(player),players_[player].melds.size())) return {};
#endif
  const auto context = make_score_context(
      player, WinMethod::Tsumo, current_draw_tile_.type, 0, false, false);
  return Scorer::score(concealed_counts(player), players_[player].melds.span(),
                       profile_, context);
}

ScoreResult Game::score_ron(std::uint8_t player, Tile tile, bool chankan,
                            bool houtei) const noexcept {
  if (!completes_hand(player, tile)) {
    return {};
  }
  auto counts = concealed_counts(player);
  ++counts[tile.type];
  const auto context = make_score_context(player, WinMethod::Ron, tile.type,
                                          tile.red ? 1 : 0, chankan, houtei);
  return Scorer::score(counts, players_[player].melds.span(), profile_,
                       context);
}

ScoreContext Game::make_score_context(std::uint8_t player, WinMethod method,
                                      TileType winning_tile,
                                      std::uint8_t extra_red, bool chankan,
                                      bool houtei) const noexcept {
  ScoreContext context{};
  context.method = method;
  context.winning_tile = winning_tile;
  context.seat_wind = seat_wind(player);
  context.round_wind = round_wind_;
  context.riichi = players_[player].riichi;
  context.double_riichi = players_[player].double_riichi;
  context.ippatsu = players_[player].ippatsu_active;
  context.rinshan =
      method == WinMethod::Tsumo && current_draw_source_ == DrawSource::Rinshan;
  context.chankan = chankan;
  context.haitei = method == WinMethod::Tsumo && current_draw_is_last_live_;
  context.houtei = houtei;
  context.tenhou = method == WinMethod::Tsumo && player == dealer_ &&
                   !any_call_made_ && players_[player].river.empty();
  context.chiihou = method == WinMethod::Tsumo && player != dealer_ &&
                    !any_call_made_ && players_[player].river.empty();
  context.renhou = method == WinMethod::Ron &&
                   pending_.kind == PendingKind::Discard && player != dealer_ &&
                   !any_call_made_ && players_[player].river.empty();
  context.tsubame_gaeshi =
      method == WinMethod::Ron && pending_.kind == PendingKind::Discard &&
      !players_[pending_.source].river.empty() &&
      players_[pending_.source].river.back().riichi_declaration;
  context.kanburi = method == WinMethod::Ron &&
                    pending_.kind == PendingKind::Discard &&
                    pending_.from_kan_replacement;
  context.dora_indicator_count = wall_.visible_dora_count();
  context.ura_dora_indicator_count = wall_.visible_dora_count();
  for (std::uint8_t index = 0; index < wall_.visible_dora_count(); ++index) {
    context.dora_indicators[index] = wall_.dora_indicator(index).type;
    context.ura_dora_indicators[index] = wall_.ura_dora_indicator(index).type;
  }
  context.aka_dora_count =
      static_cast<std::uint8_t>(red_count(player) + extra_red);
  context.kita_count = players_[player].kita_count;
  return context;
}

bool Game::remove_exact_tile(PlayerState &player, Tile tile) noexcept {
  for (std::uint8_t index = 0; index < player.concealed.size(); ++index) {
    if (player.concealed[index] == tile) {
      return player.concealed.erase_at(index);
    }
  }
  return false;
}

std::uint8_t Game::remove_tiles_of_type(PlayerState &player, TileType type,
                                        std::uint8_t amount, bool red_first) noexcept {
  std::uint8_t red_removed = 0;
  for (const bool red : {red_first, !red_first}) {
    for (std::uint8_t index = 0;
         index < player.concealed.size() && amount != 0;) {
      const auto tile = player.concealed[index];
      if (tile.type == type && tile.red == red) {
        red_removed =
            static_cast<std::uint8_t>(red_removed + (tile.red ? 1 : 0));
        static_cast<void>(player.concealed.erase_at(index));
        --amount;
      } else {
        ++index;
      }
    }
  }
  return red_removed;
}

bool Game::has_tile_type(const PlayerState &player, TileType type,
                         std::uint8_t amount) const noexcept {
  return count_tile_type(player, type) >= amount;
}

std::uint8_t Game::count_tile_type(const PlayerState &player,
                                   TileType type) const noexcept {
  std::uint8_t count = 0;
  for (const auto tile : player.concealed) {
    count = static_cast<std::uint8_t>(count + (tile.type == type));
  }
  return count;
}

bool Game::add_tile(PlayerState &player, Tile tile) noexcept {
  return tile.valid() && player.concealed.push_back(tile);
}

bool Game::draw_live_for(std::uint8_t player) noexcept {
  const auto tile = wall_.draw_live();
  if (!tile.has_value() || !add_tile(players_[player], *tile)) {
    return false;
  }
  players_[player].temporary_furiten = false;
  current_player_ = player;
  current_draw_source_ = DrawSource::LiveWall;
  current_draw_tile_ = *tile;
  current_draw_is_last_live_ = wall_.live_tiles_remaining() == 0;
  current_draw_from_kan_replacement_ = false;
  kuikae_forbidden_.reset();
  phase_ = Phase::Discard;
  return true;
}

bool Game::draw_replacement_for(std::uint8_t player, bool from_kan) noexcept {
  const auto tile = wall_.draw_replacement();
  if (!tile.has_value() || !add_tile(players_[player], *tile)) {
    return false;
  }
  players_[player].temporary_furiten = false;
  current_player_ = player;
  current_draw_source_ = DrawSource::Rinshan;
  current_draw_tile_ = *tile;
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = from_kan;
  kuikae_forbidden_.reset();
  phase_ = Phase::Discard;
  return true;
}

void Game::clear_all_ippatsu() noexcept {
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    players_[player].ippatsu_active = false;
  }
}

void Game::apply_delta(std::uint8_t player, std::int32_t delta) noexcept {
  players_[player].points += delta;
  result_.point_deltas[player] += delta;
}

void Game::create_discard(std::uint8_t player, Tile tile,
                          bool riichi) noexcept {
  auto &state = players_[player];
  const bool already_riichi = state.riichi;
  const bool double_riichi = !any_call_made_ && state.river.empty();
  const bool from_kan_replacement = current_draw_from_kan_replacement_;
  static_cast<void>(remove_exact_tile(state, tile));
  static_cast<void>(state.river.push_back(
      Discard{.tile = tile, .riichi_declaration = riichi}));
  if (!is_terminal_or_honor_tile(tile)) {
    state.nagashi_eligible = false;
  }
  if (riichi && !profile_.mahjax) {
    state.riichi = true;
    state.double_riichi = double_riichi;
    state.ippatsu_active = true;
    apply_delta(player, -1000);
    ++riichi_sticks_;
  } else if (already_riichi) {
    state.ippatsu_active = false;
  }
  if (reveal_dora_after_discard_) {
    static_cast<void>(wall_.reveal_next_dora());
    reveal_dora_after_discard_ = false;
  }
  pending_ = PendingEvent{
      .kind = PendingKind::Discard,
      .source = player,
      .tile = tile,
      .last_live_tile = current_draw_is_last_live_ ||
                        (profile_.mahjax && wall_.live_tiles_remaining() == 0),
      .from_kan_replacement = from_kan_replacement,
      .declaring = riichi && profile_.mahjax,
  };
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  kuikae_forbidden_.reset();
  phase_ = Phase::Reaction;
}

void Game::begin_closed_kan(std::uint8_t player, TileType type) noexcept {
  auto &state = players_[player];
  const auto red_removed = remove_tiles_of_type(state, type, 4);
  clear_all_ippatsu();
  any_call_made_ = true;
  pending_ = PendingEvent{
      .kind = PendingKind::ClosedKan,
      .source = player,
      .tile = Tile{.type = type, .red = red_removed != 0},
  };
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  phase_ = Phase::Reaction;
}

void Game::begin_added_kan(std::uint8_t player, Tile tile,
                           std::uint8_t meld_index) noexcept {
  static_cast<void>(remove_exact_tile(players_[player], tile));
  // In red_4p the kan must survive chankan before it interrupts ippatsu.
  // A winner robbing this tile can still score both yaku.
  if (!profile_.mahjax) clear_all_ippatsu();
  any_call_made_ = true;
  pending_ = PendingEvent{
      .kind = PendingKind::AddedKan,
      .source = player,
      .tile = tile,
      .meld_index = meld_index,
  };
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  phase_ = Phase::Reaction;
}

void Game::begin_kita(std::uint8_t player) noexcept {
  static_cast<void>(remove_exact_tile(players_[player], Tile{.type = kNorth}));
  ++players_[player].kita_count;
  clear_all_ippatsu();
  any_call_made_ = true;
  pending_ = PendingEvent{
      .kind = PendingKind::Kita,
      .source = player,
      .tile = Tile{.type = kNorth},
  };
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  phase_ = Phase::Reaction;
}

void Game::finalize_closed_kan() noexcept {
  if (profile_.mahjax && reveal_dora_after_discard_) {
    static_cast<void>(wall_.reveal_next_dora());
    reveal_dora_after_discard_ = false;
  }
  auto &state = players_[pending_.source];
  static_cast<void>(state.melds.push_back(Meld{
      .kind = MeldKind::Quad,
      .tile = pending_.tile.type,
      .open = false,
      .red_count = static_cast<std::uint8_t>(pending_.tile.red ? 1 : 0),
  }));
  ++total_kans_;
  ++kans_by_player_[pending_.source];
  static_cast<void>(wall_.reveal_next_dora());
  const auto source = pending_.source;
  pending_ = PendingEvent{};
  if (!draw_replacement_for(source, true)) {
    finish_exhaustive_draw();
  }
}

void Game::finalize_added_kan() noexcept {
  if (profile_.mahjax) clear_all_ippatsu();
  if (profile_.mahjax && reveal_dora_after_discard_) {
    static_cast<void>(wall_.reveal_next_dora());
    reveal_dora_after_discard_ = false;
  }
  auto &meld = players_[pending_.source].melds[pending_.meld_index];
  meld.kind = MeldKind::Quad;
  meld.red_count =
      static_cast<std::uint8_t>(meld.red_count + (pending_.tile.red ? 1 : 0));
  ++total_kans_;
  ++kans_by_player_[pending_.source];
  reveal_dora_after_discard_ = true;
  const auto source = pending_.source;
  pending_ = PendingEvent{};
  if (!draw_replacement_for(source, true)) {
    finish_exhaustive_draw();
  }
}

void Game::finalize_kita() noexcept {
  const auto source = pending_.source;
  pending_ = PendingEvent{};
  if (!draw_replacement_for(source, false)) {
    finish_exhaustive_draw();
  }
}

void Game::record_pao(std::uint8_t player) noexcept {
  if (!profile_.mahjax) return;
  int dragons = 0, winds = 0;
  for (const auto &meld : players_[player].melds) {
    if (!meld.open || meld.kind == MeldKind::Sequence) continue;
    dragons += is_dragon(meld.tile);
    winds += is_wind(meld.tile);
  }
  if ((dragons == 3 && is_dragon(pending_.tile.type)) ||
      (winds == 4 && is_wind(pending_.tile.type)))
    players_[player].pao_from = pending_.source;
}

void Game::claim_pon(const Reaction &reaction) noexcept {
  const auto red_removed =
      remove_tiles_of_type(players_[reaction.player], pending_.tile.type, 2, reaction.use_red);
  static_cast<void>(players_[reaction.player].melds.push_back(Meld{
      .kind = MeldKind::Triplet,
      .tile = pending_.tile.type,
      .open = true,
      .red_count =
          static_cast<std::uint8_t>(red_removed + (pending_.tile.red ? 1 : 0)),
  }));
  record_pao(reaction.player);
  mark_pending_discard_called();
  clear_all_ippatsu();
  any_call_made_ = true;
  kuikae_forbidden_ = kuikae_for_call(pending_.tile.type);
  pending_ = PendingEvent{};
  current_player_ = reaction.player;
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  phase_ = Phase::Discard;
}

void Game::claim_chi(const Reaction &reaction) noexcept {
  std::uint8_t red_removed = 0;
  for (std::uint8_t offset = 0; offset < 3; ++offset) {
    const auto type = static_cast<TileType>(reaction.chi_start + offset);
    if (type != pending_.tile.type) {
      red_removed = static_cast<std::uint8_t>(
          red_removed +
          remove_tiles_of_type(players_[reaction.player], type, 1, reaction.use_red));
    }
  }
  static_cast<void>(players_[reaction.player].melds.push_back(Meld{
      .kind = MeldKind::Sequence,
      .tile = reaction.chi_start,
      .open = true,
      .red_count =
          static_cast<std::uint8_t>(red_removed + (pending_.tile.red ? 1 : 0)),
  }));
  mark_pending_discard_called();
  clear_all_ippatsu();
  any_call_made_ = true;
  kuikae_forbidden_ = kuikae_for_call(pending_.tile.type,reaction.chi_start);
  pending_ = PendingEvent{};
  current_player_ = reaction.player;
  current_draw_source_ = DrawSource::None;
  current_draw_tile_ = {};
  current_draw_is_last_live_ = false;
  current_draw_from_kan_replacement_ = false;
  phase_ = Phase::Discard;
}

void Game::claim_open_kan(const Reaction &reaction) noexcept {
  const auto red_removed =
      remove_tiles_of_type(players_[reaction.player], pending_.tile.type, 3);
  static_cast<void>(players_[reaction.player].melds.push_back(Meld{
      .kind = MeldKind::Quad,
      .tile = pending_.tile.type,
      .open = true,
      .red_count =
          static_cast<std::uint8_t>(red_removed + (pending_.tile.red ? 1 : 0)),
  }));
  ++total_kans_;
  ++kans_by_player_[reaction.player];
  record_pao(reaction.player);
  mark_pending_discard_called();
  clear_all_ippatsu();
  any_call_made_ = true;
  reveal_dora_after_discard_ = true;
  pending_ = PendingEvent{};
  kuikae_forbidden_.reset();
  if (!draw_replacement_for(reaction.player, true)) {
    finish_exhaustive_draw();
  }
}

void Game::mark_pending_discard_called() noexcept {
  if (pending_.kind != PendingKind::Discard ||
      players_[pending_.source].river.empty()) {
    return;
  }
  players_[pending_.source].river.back().called = true;
  players_[pending_.source].nagashi_eligible = false;
}

void Game::resolve_no_claim() noexcept {
  switch (pending_.kind) {
  case PendingKind::Discard: {
    maybe_finish_abortive_after_discard();
    if (phase_ == Phase::Finished) {
      return;
    }
    const auto next = next_player(pending_.source);
    pending_ = PendingEvent{};
    if (!draw_live_for(next)) {
      finish_exhaustive_draw();
    }
    return;
  }
  case PendingKind::Kita:
    finalize_kita();
    return;
  case PendingKind::AddedKan:
    finalize_added_kan();
    return;
  case PendingKind::ClosedKan:
    finalize_closed_kan();
    return;
  case PendingKind::None:
    return;
  }
}

void Game::finish_tsumo(std::uint8_t player,
                        const ScoreResult &score) noexcept {
  const auto payment = Scorer::payments(score, profile_, WinMethod::Tsumo,
                                        player, std::nullopt, dealer_, honba_);
  if (!payment.valid) {
    return;
  }
  const auto liable = players_[player].pao_from;
  if (liable != kNoPlayer) {
    apply_delta(player, payment.deltas[player]);
    apply_delta(liable, -payment.deltas[player]);
  } else {
    for (std::uint8_t seat = 0; seat < profile_.player_count; ++seat)
      apply_delta(seat, payment.deltas[seat]);
  }
  if (riichi_sticks_ != 0) {
    apply_delta(player, static_cast<std::int32_t>(riichi_sticks_) * 1000);
    riichi_sticks_ = 0;
  }
  result_.reason = EndReason::Tsumo;
  result_.win_han[player] = score.han;
  result_.win_yakuman[player] = score.yakuman_multiplier;
  static_cast<void>(result_.winners.push_back(player));
  result_.dealer_continues = player == dealer_;
  phase_ = Phase::Finished;
  pending_ = PendingEvent{};
}

RIICHI_DEVICE_CALL void Game::finish_ron(std::span<const std::uint8_t> winners) noexcept {
  if (!profile_.mahjax && pending_.kind == PendingKind::Discard &&
      players_[pending_.source].river.back().riichi_declaration) {
    // A declaration discard claimed for ron never establishes riichi.
    auto &declarer = players_[pending_.source];
    apply_delta(pending_.source, 1000);
    --riichi_sticks_;
    declarer.riichi = false;
    declarer.double_riichi = false;
    declarer.ippatsu_active = false;
  }
  const bool chankan = pending_.kind == PendingKind::AddedKan ||
                       pending_.kind == PendingKind::ClosedKan;
  const bool houtei =
      pending_.kind == PendingKind::Discard && pending_.last_live_tile;
  for (const auto winner : winners) {
    const auto score = score_ron(winner, pending_.tile, chankan, houtei);
    const std::uint8_t bonus = profile_.mahjax && !result_.winners.empty() ? 0 : honba_;
    const auto payment =
        Scorer::payments(score, profile_, WinMethod::Ron, winner,
                         pending_.source, dealer_, bonus);
    if (!payment.valid) {
      continue;
    }
    for (std::uint8_t seat = 0; seat < profile_.player_count; ++seat) {
      apply_delta(seat, payment.deltas[seat]);
    }
    const auto liable = players_[winner].pao_from;
    if (liable != kNoPlayer) {
      const auto share = (payment.deltas[winner] + 300 * bonus) / 2;
      apply_delta(pending_.source, share);
      apply_delta(liable, -share);
    }
    static_cast<void>(result_.winners.push_back(winner));
    result_.win_han[winner] = score.han;
    result_.win_yakuman[winner] = score.yakuman_multiplier;
  }
  if (riichi_sticks_ != 0 && !result_.winners.empty()) {
    for (std::uint8_t distance = 1; distance < profile_.player_count;
         ++distance) {
      const auto player = static_cast<std::uint8_t>(
          (pending_.source + distance) % profile_.player_count);
      if (std::find(result_.winners.begin(), result_.winners.end(), player) !=
          result_.winners.end()) {
        apply_delta(player, static_cast<std::int32_t>(riichi_sticks_) * 1000);
        riichi_sticks_ = 0;
        break;
      }
    }
  }
  result_.reason = EndReason::Ron;
  result_.loser = pending_.source;
  result_.dealer_continues =
      std::find(result_.winners.begin(), result_.winners.end(), dealer_) !=
      result_.winners.end();
  phase_ = Phase::Finished;
  pending_ = PendingEvent{};
}

RIICHI_DEVICE_CALL void Game::finish_exhaustive_draw() noexcept {
  FixedVector<std::uint8_t, 3> nagashi;
  if (profile_.nagashi_mangan) {
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      if (players_[player].nagashi_eligible &&
          !players_[player].river.empty()) {
        static_cast<void>(nagashi.push_back(player));
      }
    }
  }
  if (!nagashi.empty()) {
    finish_nagashi_mangan(nagashi.span());
    return;
  }

  FixedVector<std::uint8_t, 4> tenpai;
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    if (HandAnalyzer::is_tenpai(concealed_counts(player),
                                players_[player].melds.span(), profile_)) {
      static_cast<void>(tenpai.push_back(player));
    }
  }
  if (!tenpai.empty() && tenpai.size() < profile_.player_count) {
    const auto gain = static_cast<std::int32_t>(3000 / tenpai.size());
    const auto loss = static_cast<std::int32_t>(
        3000 / (profile_.player_count - tenpai.size()));
    for (const auto player : tenpai) {
      apply_delta(player, gain);
    }
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      if (std::find(tenpai.begin(), tenpai.end(), player) == tenpai.end()) {
        apply_delta(player, -loss);
      }
    }
  }
  result_.reason = EndReason::ExhaustiveDraw;
  result_.dealer_continues =
      std::find(tenpai.begin(), tenpai.end(), dealer_) != tenpai.end();
  phase_ = Phase::Finished;
  pending_ = PendingEvent{};
}

void Game::finish_abortive(EndReason reason) noexcept {
  // The triple-ron confirmation still shows the pending declaration.
  // It never becomes an accepted riichi, and the next deal clears it.
  const bool declaring = reason == EndReason::TripleRon && pending_.declaring;
  result_.reason = reason;
  result_.dealer_continues = true;
  phase_ = Phase::Finished;
  pending_ = PendingEvent{};
  pending_.declaring = declaring;
}

void Game::finish_nagashi_mangan(
    std::span<const std::uint8_t> winners) noexcept {
  ScoreResult mangan{};
  mangan.valid = true;
  mangan.basic_points = 2000;
  for (const auto winner : winners) {
    const auto payment =
        Scorer::payments(mangan, profile_, WinMethod::Tsumo, winner,
                         std::nullopt, dealer_, profile_.mahjax ? 0 : honba_);
    if (payment.valid) {
      for (std::uint8_t seat = 0; seat < profile_.player_count; ++seat) {
        apply_delta(seat, payment.deltas[seat]);
      }
    }
    static_cast<void>(result_.winners.push_back(winner));
  }
  if (!profile_.mahjax && riichi_sticks_ != 0 && !result_.winners.empty()) {
    apply_delta(result_.winners[0],
                static_cast<std::int32_t>(riichi_sticks_) * 1000);
    riichi_sticks_ = 0;
  }
  result_.reason = EndReason::NagashiMangan;
  result_.dealer_continues = profile_.mahjax
      ? HandAnalyzer::is_tenpai(concealed_counts(dealer_), players_[dealer_].melds.span(), profile_)
      :
      std::find(result_.winners.begin(), result_.winners.end(), dealer_) !=
      result_.winners.end();
  phase_ = Phase::Finished;
  pending_ = PendingEvent{};
}

void Game::maybe_finish_abortive_after_discard() noexcept {
  if (pending_.kind != PendingKind::Discard) {
    return;
  }
  if (profile_.abortive_four_riichi) {
    std::uint8_t riichi_players = 0;
    for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
      riichi_players =
          static_cast<std::uint8_t>(riichi_players + players_[player].riichi);
    }
    if (riichi_players == profile_.player_count) {
      finish_abortive(EndReason::FourRiichi);
      return;
    }
  }
  if (profile_.abortive_four_winds && profile_.player_count == 4 &&
      !any_call_made_) {
    const auto first =
        players_[0].river.empty() ? Tile{} : players_[0].river[0].tile;
    if (first.valid() && is_wind(first.type)) {
      bool same = true;
      for (std::uint8_t player = 1; player < 4; ++player) {
        if (players_[player].river.empty() ||
            players_[player].river[0].called ||
            players_[player].river[0].tile.type != first.type) {
          same = false;
          break;
        }
      }
      if (same && !players_[0].river[0].called) {
        finish_abortive(EndReason::FourWinds);
        return;
      }
    }
  }
  if (profile_.abortive_four_kans && total_kans_ == 4) {
    std::uint8_t owners = 0;
    for (const auto count : kans_by_player_) {
      owners = static_cast<std::uint8_t>(owners + (count != 0));
    }
    if (owners > 1) {
      finish_abortive(EndReason::FourKans);
    }
  }
}

bool Game::all_rivers_no_calls() const noexcept {
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    for (const auto &discard : players_[player].river) {
      if (discard.called) {
        return false;
      }
    }
  }
  return true;
}

RIICHI_DEVICE_CALL bool Game::response_can_ron(std::uint8_t player) const noexcept {
  if (player >= profile_.player_count || player == pending_.source ||
      pending_.kind == PendingKind::None ||
      (pending_.kind == PendingKind::Kita && !profile_.kita_can_be_ron) ||
      !completes_hand(player, pending_.tile) || is_permanent_furiten(player) ||
      players_[player].temporary_furiten || players_[player].riichi_furiten) {
    return false;
  }
  const bool chankan = pending_.kind == PendingKind::AddedKan ||
                       pending_.kind == PendingKind::ClosedKan;
  const bool houtei =
      pending_.kind == PendingKind::Discard && pending_.last_live_tile;
  const auto score = score_ron(player, pending_.tile, chankan, houtei);
  if (!score.valid) {
    return false;
  }
  if (pending_.kind == PendingKind::ClosedKan &&
      (!profile_.allow_kokushi_ankan_chankan ||
       (!score.has(Yaku::KokushiMusou) && !score.has(Yaku::Kokushi13Wait)))) {
    return false;
  }
  return true;
}

void Game::mark_missed_wins(std::span<const Reaction> selected) noexcept {
  // red_4p never opens a ron window on an ankan. A different wait must
  // remain available, even if the player was already in riichi.
  if (profile_.mahjax && pending_.kind == PendingKind::ClosedKan) return;
  for (std::uint8_t player = 0; player < profile_.player_count; ++player) {
    if (player == pending_.source ||
        selected[player].kind == ReactionKind::Ron ||
        !completes_hand(player, pending_.tile) ||
        is_permanent_furiten(player)) {
      continue;
    }
    if (players_[player].riichi) {
      players_[player].riichi_furiten = true;
    } else {
      players_[player].temporary_furiten = true;
    }
  }
}

} // namespace riichi
