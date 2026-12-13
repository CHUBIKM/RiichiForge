"""Freeze a cohort before testing. Only private, local files contain game identifiers and events."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

try:
    from orjson import loads
except ImportError:
    from json import loads

REVISION = "f9a5a0dca2ce4a09d73749582694803c96b04b04"
SHARDS = {
    "tenhou-00000.parquet": "fdaaac624da4f8d79d89a447b8c204757d7d04a903c22d16993bf27ba7c54cfe",
    "tenhou-00001.parquet": "2a229413dd1af25b2f2b80f419d111e7da07ff59c82b3e182a92205a5f52962e",
}
TILES = {f"{i + 1}{s}": 9 * j + i for j, s in enumerate("mps") for i in range(9)}
TILES.update({s: 27 + i for i, s in enumerate("ESWNPFC")})
TILES.update({f"5{s}r": 34 + i for i, s in enumerate("mps")})
BASE = list(range(34)) + [4, 13, 22]
COUNTS = [3 if i in (4, 13, 22) else 4 for i in range(34)] + [1, 1, 1]
NO_TILE = 255


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def wall(initial, live, replacement, dora, ura, reverse=False):
    # WallReplay layout. The unknown suffix / hidden indicators have no
    # evidence in MJAI. Fill only unobserved slots, in ascending tile order.
    check(len(initial) == 52 and len(live) + len(replacement) <= 70, "draw count")
    check(
        len(replacement) <= 4 and 1 <= len(dora) <= 5 and len(ura) <= len(dora),
        "dead wall",
    )
    deck = [-1] * 136
    deck[84:] = initial
    deck[84 - len(live) : 84] = live[::-1]
    deck[10 : 10 + len(replacement)] = replacement
    for i, t in enumerate(dora):
        deck[9 - 2 * i] = t
    for i, t in enumerate(ura):
        deck[8 - 2 * i] = t
    remaining = COUNTS.copy()
    for t in deck:
        if t >= 0:
            remaining[t] -= 1
    check(min(remaining) >= 0, "tile multiplicity")
    order = range(36, -1, -1) if reverse else range(37)
    fill = (t for t in order for _ in range(remaining[t]))
    return bytes(next(fill) if t < 0 else t for t in deck)


def convert(raw, reverse=False):
    """Return one bounded action tape per hand. A ron record has a winner bitset."""
    events = iter(map(loads, raw.splitlines()))
    first = next(events)
    check(
        first["type"] == "start_game"
        and first["kyoku_first"] == 0
        and first["aka_flag"],
        "rules",
    )
    hands = []
    for start in events:
        if start["type"] == "end_game":
            check(hands and next(events, None) is None, "game boundary")
            return hands
        check(start["type"] == "start_kyoku", "hand boundary")
        check(
            len(start["tehais"]) == 4 and all(len(h) == 13 for h in start["tehais"]),
            "deal",
        )
        initial = [TILES[t] for h in start["tehais"] for t in h]
        live, replacement, dora, ura = [], [], [TILES[start["dora_marker"]]], []
        scores = start["scores"].copy()
        check(
            len(scores) == 4 and sum(scores) + start["kyotaku"] * 1000 == 100000,
            "points",
        )
        actions = bytearray()
        draw, drawer, rinshan, winner, target, outcome = NO_TILE, -1, False, 0, -1, 0
        last = None
        for e in events:
            k = e["type"]
            if k == "end_kyoku":
                break
            if k == "dora":
                dora.append(TILES[e["dora_marker"]])
                continue
            if k == "ryukyoku":
                if draw != NO_TILE:  # kyuushu kyuuhai
                    actions.extend((85, drawer, draw, NO_TILE))
                outcome = 3
            else:
                a = e["actor"]
                check(0 <= a < 4, "seat")
                if k == "tsumo":
                    check(draw == NO_TILE, "double draw")
                    draw, drawer = TILES[e["pai"]], a
                    (replacement if rinshan else live).append(draw)
                    rinshan = False
                    continue
                if k == "reach_accepted":
                    scores[a] -= 1000
                    continue
                if k == "reach":
                    check(draw != NO_TILE and drawer == a, "reach")
                    actions.extend((72, a, draw, NO_TILE))
                    continue
                if k in ("pon", "chi", "daiminkan"):
                    t = TILES[e["pai"]]
                    check(last == (e["target"], t) and draw == NO_TILE, "call source")
                    used = [TILES[x] for x in e["consumed"]]
                    red = int(max(used) >= 34)
                    if k == "chi":
                        ranks = sorted([BASE[t]] + [BASE[x] for x in used])
                        check(
                            ranks == list(range(ranks[0], ranks[0] + 3))
                            and ranks[0] // 9 == ranks[-1] // 9,
                            "chi",
                        )
                        code = 78 + 2 * (BASE[t] - ranks[0]) + red
                    else:
                        check(
                            len(used) == 2 + (k == "daiminkan")
                            and all(BASE[x] == BASE[t] for x in used),
                            "pon",
                        )
                        code = 77 if k == "daiminkan" else 75 + red
                    actions.extend((code, a, NO_TILE, t))
                    rinshan = k == "daiminkan"
                    continue
                check(draw == NO_TILE or drawer == a, "draw seat")
                if k == "dahai":
                    t = TILES[e["pai"]]
                    check(not e["tsumogiri"] or t == draw, "tsumogiri")
                    actions.extend((71 if e["tsumogiri"] else t, a, draw, t))
                    last = (a, t)
                elif k in ("ankan", "kakan"):
                    t = TILES[e["consumed"][0] if k == "ankan" else e["pai"]]
                    check(
                        draw != NO_TILE
                        and all(BASE[TILES[x]] == BASE[t] for x in e["consumed"]),
                        "kan",
                    )
                    actions.extend((37 + BASE[t], a, draw, t))
                    last, rinshan = (a, t), True
                elif k == "hora":
                    check(
                        target in (-1, e["target"]) and not winner & (1 << a),
                        "win target",
                    )
                    target = e["target"]
                    winner |= 1 << a
                    if a == target:
                        check(draw != NO_TILE, "win without draw")
                        outcome = 1
                        actions.extend((73, a, draw, NO_TILE))
                    else:
                        check(last is not None and last[0] == target, "ron source")
                        outcome = 2
                    markers = [TILES[t] for t in e["ura_markers"]]
                    check(not ura or not markers or markers == ura, "ura")
                    ura = markers or ura
                else:
                    raise ValueError("unknown event " + k)
                draw = NO_TILE
            if k in ("hora", "ryukyoku"):
                check(len(e["deltas"]) == 4, "payments")
                scores = [s + d for s, d in zip(scores, e["deltas"])]
        check(outcome and actions and k == "end_kyoku", "missing result")
        if outcome == 2:
            actions.extend((74, winner, NO_TILE, target))
        rnd = "ESW".index(start["bakaze"]) * 4 + start["kyoku"] - 1
        meta = [
            rnd,
            start["oya"],
            start["honba"],
            start["kyotaku"],
            *start["scores"],
            *scores,
            outcome,
            winner,
            target,
            len(dora),
            len(live),
            len(replacement),
        ]
        hands.append(
            (wall(initial, live, replacement, dora, ura, reverse), meta, actions)
        )
    raise ValueError("missing end_game")


def cohort(root, n):
    import pyarrow.parquet as pq

    candidates = {}
    rows = 0
    for name, expected in SHARDS.items():
        path = root / name
        with path.open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == expected,
                "wrong shard digest",
            )
        file = pq.ParquetFile(path)
        for group in range(file.num_row_groups):
            cols = file.read_row_group(
                group, columns=["game_id", "source", "aka_flag", "kyoku_first"]
            )
            for i, row in enumerate(cols.to_pylist()):
                rows += 1
                if (
                    row["source"] == "nanfeng"
                    and row["aka_flag"]
                    and row["kyoku_first"] == 0
                ):
                    candidates.setdefault(row["game_id"], (name, group, i))
    chosen = sorted(candidates)[:n]
    check(len(chosen) == n > 0, "insufficient eligible games")
    groups = {}
    for key in chosen:
        name, group, index = candidates[key]
        groups.setdefault((name, group), {})[index] = key
    return groups, dict(
        revision=REVISION,
        shards=SHARDS,
        rows=rows,
        eligible_ids=len(candidates),
        selection="nanfeng, aka_flag, kyoku_first=0, smallest BLAKE2b-96 game_ids",
        selected=n,
        cohort_sha256=hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
    )


def pack(task):
    import pyarrow.parquet as pq

    path, group, chosen, dest, reverse = task
    buf, tape, meta, offsets, ids = bytearray(), bytearray(), [], [0], []
    errors = Counter()
    rows = pq.ParquetFile(path).read_row_group(group, columns=["events", "n_events"])
    total = 0
    for i, key in sorted(chosen.items()):
        raw = rows.column(0)[i].as_py().encode()
        check(hashlib.blake2b(raw, digest_size=12).hexdigest() == key, "event digest")
        try:
            game = convert(raw, reverse)
        except (ValueError, KeyError, IndexError, StopIteration) as exc:
            errors[str(exc)] += 1
            continue
        for deck, m, actions in game:
            buf.extend(deck)
            meta.append([*m, len(tape) // 4, len(actions) // 4])
            tape.extend(actions)
        ids.append(key)
        total += rows.column(1)[i].as_py()
        offsets.append(len(meta))
    decks = np.frombuffer(buf, np.int8).reshape(-1, 136)
    info = np.asarray(meta, np.int32).reshape(-1, 20)
    first_deals = [
        hashlib.sha256(decks[h, 84:].tobytes() + decks[h, 9:10].tobytes()).digest()
        for h in offsets[:-1]
    ]
    np.savez(
        dest,
        decks=decks,
        meta=info,
        tape=np.frombuffer(tape, np.uint8).reshape(-1, 4),
        offsets=np.array(offsets, np.int32),
        ids=np.array(ids),
    )
    return (len(ids), len(meta), len(tape) // 4, total), errors, first_deals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--reverse-fill",
        action="store_true",
        help="reverse only the unobserved tile order",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    groups, summary = cohort(args.root, args.n)
    summary["reverse_fill"] = args.reverse_fill
    print(summary, flush=True)
    tasks = [
        (
            args.root / name,
            g,
            groups[name, g],
            args.out / f"part-{k:03}.npz",
            args.reverse_fill,
        )
        for k, (name, g) in enumerate(sorted(groups))
    ]
    counts, errors, deals = np.zeros(4, np.int64), Counter(), set()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (stats, rejected, digests) in enumerate(pool.map(pack, tasks)):
            counts += stats
            errors.update(rejected)
            deals.update(digests)
            print(i, counts.tolist(), dict(errors), flush=True)
    summary.update(zip(("parsed", "hands", "records", "events"), map(int, counts)))
    summary.update(
        errors=dict(errors), unique_initial_deals=len(deals), parts=len(tasks)
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
