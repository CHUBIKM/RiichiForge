#pragma once
#include "riichi/policy_frame.hpp"
#ifdef __CUDACC_RTC__
#define MJ_SEPARATE __noinline__
#else
#define MJ_SEPARATE
#endif
namespace riichi {
using U64 = unsigned long long;
using U8 = unsigned char;

// Benchmark only. Reorder the same 136 physical tiles for our round-robin
// deal, forward draw order and interleaved dora/ura slots.
struct WallReplay {
    static void load(Game &g, const signed char *deck) {
        Wall &w = g.wall_;
        for (int j = 0; j < 136; ++j) {
            const int ix = j < 52    ? 84 + (j % 4) * 13 + j / 4
                           : j < 122 ? 135 - j
                           : j < 132 ? 131 - j
                                     : j - 122;
            const int t = deck[ix];
            w.tiles_[j] = {TileType(t < 34 ? t : 4 + 9 * (t - 34)), t >= 34};
        }
        w.live_front_ = 0;
        for (int p = 0; p < 4; ++p)
            g.players_[p].concealed.clear();
        for (int j = 0; j < 52; ++j)
            static_cast<void>(g.add_tile(g.players_[j % 4], *w.draw_live()));
        static_cast<void>(g.draw_live_for(g.dealer_));
    }
    static Tile drawn(const Game &g) { return g.current_draw_tile_; }
};

struct Lane {
    explicit Lane(RuleProfile profile = RuleProfile::mahjong_soul_four_player()) : match(profile) {}
    Match match;
    U64 seed{}, root{};
    long long job{};
    int hands{}, decisions{}, transitions{}, forced{}, error{}, in_hand{};
    U8 dealer{}, seat{}, responder{};
    FixedVector<Reaction, 4> replies;
    TurnActionList turns;
    ReactionList reactions;
    int hist[10]{};

    void start(U64 base, long long id, const signed char *deck = nullptr, int initial = -1) {
        job = id;
        seed = base;
        root = hand_seed(seed, id);
        dealer = initial < 0 ? id % 4 : initial;
        hands = decisions = transitions = forced = error = in_hand = responder = seat = 0;
        for (int &h : hist)
            h = 0;
        replies.clear();
        match.reset(root, dealer);
        if (deck)
            WallReplay::load(match.game(), deck);
    }

    bool tick() {
        ++transitions;
        if (++in_hand > 512)
            error = 1;
        return !error;
    }

    // Each simultaneous response remains private until the last responder.
    // policy=true matches the project's automatic wins and sole actions.
    MJ_SEPARATE void seek(bool policy) {
        Game &g = match.game();
        while (!error && !match.finished()) {
            if (g.phase() == Phase::Finished) {
                ++hist[int(g.result().reason)];
                if (++hands > 256 || !match.advance(hand_seed(root, hands))) {
                    error = 2;
                    return;
                }
                in_hand = 0;
                continue;
            }
            if (g.phase() == Phase::Discard) {
                seat = g.current_player();
                turns = g.legal_turn_actions();
                if (turns.empty()) {
                    error = 3;
                    return;
                }
                if (!policy || (turns.size() > 1 && turns[0].kind != TurnActionKind::Tsumo))
                    return;
                if (!g.apply_turn_action(seat, turns[0])) {
                    error = 4;
                    return;
                }
                ++forced;
                tick();
                continue;
            }
            while (responder < 4) {
                seat = responder++;
                reactions = g.legal_reactions(seat);
                if (reactions.empty())
                    continue;
                const bool ron = policy && reactions.size() > 1 && reactions[1].kind == ReactionKind::Ron;
                if (!ron && reactions.size() > 1)
                    return;
                if (!replies.push_back(reactions[ron ? 1 : 0])) {
                    error = 5;
                    return;
                }
                ++forced;
            }
            if (!g.resolve_reactions(replies.span())) {
                error = 6;
                return;
            }
            replies.clear();
            responder = 0;
            tick();
        }
    }
    int count() const { return match.game().phase() == Phase::Discard ? turns.size() : reactions.size(); }
    MJ_SEPARATE void choose(int index, bool policy) {
        if (index < 0 || index >= count()) {
            error = 7;
            return;
        }
        Game &g = match.game();
        if (g.phase() == Phase::Discard) {
            if (!g.apply_turn_action(seat, turns[index])) {
                error = 8;
                return;
            }
            tick();
        } else if (!replies.push_back(reactions[index])) {
            error = 9;
            return;
        }
        ++decisions;
        seek(policy);
    }
    void emit(unsigned *row) const {
        if (match.finished() || error) {
            for (int i = 0; i < 96; ++i)
                row[i] = 0;
            return;
        }
        pack_frame(row, seed, 0, match, dealer, seat, turns, reactions, job, decisions, hands);
    }
    void stats(int *out) const {
        out[0] = error;
        out[1] = match.finished();
        out[2] = decisions;
        out[3] = hands;
        out[4] = transitions;
        out[5] = forced;
        for (int p = 0; p < 4; ++p) {
            out[6 + p] = match.game().player(p).points;
            out[10 + p] = match.settlement().placements[p];
            out[14 + p] = match.settlement().score_tenths[p];
        }
        for (int j = 0; j < 10; ++j)
            out[18 + j] = hist[j];
        out[28] = match.settlement().valid;
        out[29] = match.game().wall().live_tiles_remaining();
        out[30] = match.game().current_player();
        out[31] = match.game().riichi_sticks();
    }
};

#undef MJ_SEPARATE
} // namespace riichi
