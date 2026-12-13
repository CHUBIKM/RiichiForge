#pragma once
#include "device/lane.cuh"
#include "device/paired.cuh"

namespace riichi {
// 0..36 hand discard, 37..70 self-kan, 71..85 special actions.
// 86 (dummy) is reserved by MahJax for manual round transitions.
struct MahjaxLane : Lane {
    explicit MahjaxLane(RuleProfile profile = RuleProfile::mahjax_red_4p()) : Lane(profile) {}
    enum : int {
        Drawn = 71,
        Declare = 72,
        Tsumo = 73,
        Ron = 74,
        Pon = 75,
        OpenKan = 77,
        Chi = 78,
        Pass = 84,
        Abort = 85
    };
    U8 ids[24]{};
    U8 passed_ron = 0, passed_call = 0;
    bool declaring = false, confirmed = false;

    int count() const { return match.game().phase() == Phase::Finished ? 1 : Lane::count(); }
    int index(int action) const {
        for (int i = 0; i < count(); ++i)
            if (ids[i] == action)
                return i;
        return -1;
    }
    template <class List, class Item> void insert(List &list, int id, Item item) {
        int i = list.size();
        if (i >= 24 || !list.push_back(item)) {
            error = 11;
            return;
        }
        while (i && ids[i - 1] > id) {
            ids[i] = ids[i - 1];
            list[i] = list[i - 1];
            --i;
        }
        list[i] = item;
        ids[i] = U8(id);
    }
    void offer_turn() {
        auto &g = match.game();
        seat = g.current_player();
        turns.clear();
        const auto draw = WallReplay::drawn(g);
        const auto &self = g.player(seat);
        bool can_declare = false;
        for (auto a : g.legal_turn_actions()) {
            if (a.kind == TurnActionKind::RiichiDiscard)
                can_declare = true;
            if (declaring != (a.kind == TurnActionKind::RiichiDiscard))
                continue;
            if (a.kind == TurnActionKind::Discard || declaring) {
                if (g.draw_source() != DrawSource::None && a.tile == draw) {
                    insert(turns, Drawn, a);
                    int copies = 0;
                    for (auto t : self.concealed)
                        copies += t == draw;
                    if (self.riichi || copies < 2)
                        continue;
                }
                insert(turns, tile_code(a.tile), a);
            } else {
                int id = a.kind == TurnActionKind::Tsumo           ? Tsumo
                         : a.kind == TurnActionKind::NineTerminals ? Abort
                                                                   : 37 + a.tile.type;
                insert(turns, id, a);
            }
        }
        if (!declaring && can_declare)
            insert(turns, Declare, TurnAction{TurnActionKind::RiichiDiscard, {}});
        if (turns.empty())
            error = 3;
    }
    // Keep lower-priority claims private and available after declining ron.
    // Resolve the whole reaction only once, including all ron winners.
    bool offer_reaction() {
        auto &g = match.game();
        int priority = 0;
        reactions.clear();
        for (int d = 1; d <= 3; ++d) {
            U8 p = (g.current_player() + d) % 4;
            if (passed_call & (1 << p))
                continue;
            const auto legal = g.legal_reactions(p);
            int rank = 0;
            for (auto a : legal) {
                if (a.kind == ReactionKind::Ron && !(passed_ron & (1 << p)))
                    rank = 3;
                if (rank < 2 && (a.kind == ReactionKind::Pon || a.kind == ReactionKind::OpenKan))
                    rank = 2;
                if (!rank && a.kind == ReactionKind::Chi)
                    rank = 1;
            }
            if (rank <= priority || (rank < 3 && !replies.empty()))
                continue;
            priority = rank;
            seat = p;
            reactions.clear();
            for (auto a : legal) {
                if (a.kind == ReactionKind::Pass)
                    insert(reactions, Pass, a);
                else if (rank == 3) {
                    if (a.kind == ReactionKind::Ron)
                        insert(reactions, Ron, a);
                } else if (a.kind == ReactionKind::Pon)
                    insert(reactions, Pon + a.use_red, a);
                else if (a.kind == ReactionKind::OpenKan)
                    insert(reactions, OpenKan, a);
                else if (a.kind == ReactionKind::Chi)
                    insert(reactions, Chi + 2 * (g.pending_tile()->type - a.chi_start) + a.use_red, a);
            }
            if (rank == 3)
                break;
        }
        return priority != 0;
    }
    void resolve() {
        if (!match.game().resolve_reactions(replies.span()))
            error = 6;
        replies.clear();
        passed_call = passed_ron = 0;
        tick();
    }
    void act(int i) {
        auto &g = match.game();
        const int id = ids[i];
        if (g.phase() == Phase::Finished) {
            confirmed = true;
        } else if (g.phase() == Phase::Discard) {
            if (id == Declare) {
                declaring = true;
                return;
            }
            declaring = false;
            if (!g.apply_turn_action(seat, turns[i]))
                error = 8;
            tick();
        } else if (ids[0] == Ron) {
            passed_ron |= 1 << seat;
            if (id == Ron && !replies.push_back(reactions[i]))
                error = 5;
        } else if (id == Pass) {
            passed_call |= 1 << seat;
        } else {
            if (!replies.push_back(reactions[i]))
                error = 5;
            resolve();
        }
    }
    // replay points at a bounded match of pre-dealt walls only during tests.
    RIICHI_DEVICE_CALL void seek(bool policy, const signed char *replay = nullptr, int capacity = 0) {
        auto &g = match.game();
        while (!error && !match.finished()) {
            if (g.phase() == Phase::Finished) {
                auto reason = g.result().reason;
                if (!confirmed && reason >= EndReason::FourWinds) {
                    if (reason == EndReason::FourWinds || reason == EndReason::FourRiichi)
                        seat = (g.current_player() + 1) % 4;
                    ids[0] = Abort;
                    reactions.clear();
                    if (!policy)
                        return;
                    ++forced;
                }
                confirmed = false;
                ++hist[int(reason)];
                if (++hands > 256 || !match.advance(hand_seed(root, hands))) {
                    error = 2;
                    return;
                }
                if (replay && !match.finished()) {
                    if (hands >= capacity) {
                        error = 12;
                        return;
                    }
                    WallReplay::load(g, replay + 136 * hands);
                }
                in_hand = 0;
                continue;
            }
            if (g.phase() == Phase::Discard)
                offer_turn();
            else if (!offer_reaction()) {
                resolve();
                continue;
            }
            if (!policy || error)
                return;
            int win = index(g.phase() == Phase::Discard ? Tsumo : Ron);
            if (win < 0 && count() > 1)
                return;
            ++forced;
            act(win < 0 ? 0 : win);
        }
    }
    RIICHI_DEVICE_CALL void choose(int i, bool policy, const signed char *replay = nullptr,
                                   int capacity = 0) {
        if (i < 0 || i >= count()) {
            error = 7;
            return;
        }
        act(i);
        ++decisions;
        seek(policy, replay, capacity);
    }
    void mask(unsigned *words) const {
        words[0] = words[1] = words[2] = 0;
        for (int i = 0; i < count(); ++i)
            words[ids[i] / 32] |= 1u << (ids[i] % 32);
    }
    void emit(unsigned *row) const {
        Lane::emit(row);
        if (error || match.finished())
            return;
        if (match.game().phase() == Phase::Finished) {
            row[61] = 1;
            row[62] = unsigned(TurnActionKind::NineTerminals) | (255 << 4);
        }
        mask(row + 91);
        row[94] = declaring;
        row[52] = float_bits(float(declaring));
        for (int i = 0; i < count(); ++i) {
            // Mark tsumogiri and the red copy consumed from hand. The
            // pre-existing pending-tile red bit alone cannot distinguish them.
            unsigned extra = ids[i] == Drawn ? 8192u : 0u;
            if (match.game().phase() == Phase::Reaction && reactions[i].use_red)
                extra |= 4096u;
            row[62 + i / 2] |= extra << (16 * (i % 2));
        }
    }
};
} // namespace riichi
