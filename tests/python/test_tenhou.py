"""Synthetic tests only. These records contain no Tenhou game data."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PREP = runpy.run_path(str(ROOT / "bench/tenhou/prepare.py"))
normalize = runpy.run_path(str(ROOT / "bench/tenhou/normalize.py"))["normalize"]


def test_replay_wall_reserves_all_known_tiles():
    tiles = np.repeat(np.arange(37), PREP["COUNTS"]).tolist()
    args = (tiles[:52], tiles[52:60], [36, 35], [34, 30], [31, 32])
    decks = [
        np.frombuffer(PREP["wall"](*args, reverse=flag), np.int8)
        for flag in (False, True)
    ]
    assert not np.array_equal(*decks)
    for deck in decks:
        assert sorted(deck) == tiles
        assert deck[84:].tolist() == tiles[:52]
        assert deck[83:75:-1].tolist() == tiles[52:60]
        assert deck[10:12].tolist() == [36, 35]
        assert deck[9:5:-1].tolist() == [34, 31, 30, 32]
    with pytest.raises(ValueError, match="multiplicity"):
        PREP["wall"](tiles[:52], [0], [], [34], [])


def test_tsumogiri_must_match_draw():
    names = list(PREP["TILES"])
    events = [
        dict(type="start_game", kyoku_first=0, aka_flag=True),
        dict(
            type="start_kyoku",
            tehais=[names[:13]] * 4,
            dora_marker="S",
            kyotaku=0,
            scores=[25000] * 4,
        ),
        dict(type="tsumo", actor=0, pai="5mr"),
        dict(type="dahai", actor=0, pai="5m", tsumogiri=True),
    ]
    with pytest.raises(ValueError, match="tsumogiri"):
        PREP["convert"]("\n".join(map(json.dumps, events)))


def implicit_draw():
    m = np.zeros((2, 20), np.int32)
    m[:, 4:12] = 25000
    m[0, 12] = 3
    m[0, 16] = 4
    m[0, 19] = 5
    m[1, 2:4] = [1, 1]
    m[1, 7] -= 1000
    m[1, 18:20] = [5, 1]
    tape = np.array(
        [
            [27, 0, 1, 27],
            [27, 1, 2, 27],
            [27, 2, 3, 27],
            [72, 3, 4, 255],
            [27, 3, 4, 27],
            [71, 0, 0, 0],
        ],
        np.uint8,
    )
    return np.array([0, 2], np.int32), None, m, tape


def test_implied_stick_needs_independent_header_and_is_local():
    args = implicit_draw()
    new, note = normalize(args)
    assert note["implied_sticks"] == 1 and new[2][0, 11] == 24000
    assert args[2][0, 11] == 25000
    args[2][1, 3] = 0
    assert normalize(args)[1]["implied_sticks"] == 0
    other = (np.array([0, 1, 2], np.int32), *implicit_draw()[1:])
    assert normalize(other)[1]["implied_sticks"] == 0


def test_inferred_ron_keeps_the_declaration_unpaid():
    args = implicit_draw()
    m = args[2]
    m[0, 16] = 47
    m[1, 3] = 0
    m[1, 7] = 25000
    (_, _, new, tape), stats = normalize(args)
    assert stats["inferred_triple_ron"] == 1
    assert tape[5].tolist() == [74, 7, 255, 3]
    assert new[1, 18] == 6 and new[0, 19] == 6
    assert m[0, 19] == 5
    m[0, 16] = 70
    assert normalize(args)[1]["inferred_triple_ron"] == 0
