import json
from types import SimpleNamespace

import mahjong_core as core
import mahjong_linear as native
import numpy as np
import pytest

from mahjong.rl.baselines import ShantenUkeirePolicy
from mahjong.rl.env import MatchEnv
from mahjong.rl.linear import FEATURES, clustered, load_policy, natural_step, summarize, train
from mahjong.rl.mjai_linear import project


def test_independent_python_1v3_rollout_matches_native():
    weights = np.random.default_rng(404).normal(size=len(FEATURES))
    seeds = [0, 37, 2**64 - 1]
    batch = native.batch(seeds, weights, threads=2)
    opponent = ShantenUkeirePolicy()
    for i, seed in enumerate(seeds):
        for seat in range(4):
            env = MatchEnv(seed=seed, lookahead=False)
            hand = -1
            while (decision := env.next_decision()) is not None:
                if decision.hand_number != hand:
                    hand = decision.hand_number
                    safe = [0] * 4
                    history = [0] * 4
                game = env.match.game
                info = game.observe_info(0)
                # Infer passed tiles from public discards between decisions.
                for s, player in enumerate(info["players"]):
                    new = player["river"][history[s] :]
                    history[s] += len(new)
                    for tile, _, _ in new:
                        for p, other in enumerate(info["players"]):
                            if other["riichi"]:
                                safe[p] |= 1 << tile.type
                if decision.seat == seat:
                    index = native.choose(game, seat, weights, safe)
                else:
                    index = opponent.choose(decision)
                env.step(index)
            summary = env.summary()
            records = batch["records"][i * 4 + seat]
            assert records[:, 0].tolist() == [p + 1 for p in summary["settlement"]["placements"]]
            assert records[:, 1].tolist() == summary["settlement"]["raw_points"]
            assert records[seat, 2] == sum(seat in r["winners"] for r in env.hand_results)
            assert records[seat, 3] == sum(seat == r["loser"] for r in env.hand_results)
            assert records[seat, 6] == len(env.hand_results)


def test_complete_hand_returns_and_deterministic_threads():
    weights = np.zeros(len(FEATURES))
    args = dict(seeds=[0, 2**63, 17, 888], weights=weights, train=True)
    serial = native.batch(**args)
    parallel = native.batch(**args, threads=3)
    for key in ("traces", "records", "decisions", "entropy"):
        np.testing.assert_array_equal(serial[key], parallel[key])
    traces = serial["traces"]
    assert traces.shape == (4 * serial["records"][:, 0, 6].sum(), len(FEATURES) + 1)
    # Equal scores at the start imply zero initial baseline, so lambda=1
    # must reproduce exactly the final placement target on the first hand.
    offset = 0
    for match in serial["records"]:
        np.testing.assert_allclose(traces[offset : offset + 4, -1], 1 - 2 * (match[:, 0] - 1) / 3, atol=1e-12)
        offset += 4 * match[0, 6]
    np.testing.assert_allclose(traces[:, -1].reshape(-1, 4).sum(1), 0, atol=1e-12)
    step, kl = natural_step(traces, serial["decisions"], 0.002, 0.05, 0.5)
    assert np.isfinite(step).all() and np.max(abs(step)) <= 0.500001
    assert 0 < kl <= 0.05**2 / 2 + 1e-12
    assert step @ (traces[:, :-1].T @ traces[:, -1]) > 0


def test_clustered_evaluation_and_input_guards():
    w = np.linspace(-1, 1, len(FEATURES))
    mirror = native.batch([55, 87, 110], w, opponent=w)
    info, ranks = summarize(mirror["records"])
    assert info["rank"] == dict(mean=2.5, ci95=[2.5, 2.5])
    assert info["placements"] == [3] * 4
    with pytest.raises(ValueError):
        clustered(ranks[:1])
    with pytest.raises(ValueError):
        summarize(mirror["records"][:-1])
    for bad in (dict(threads=0), dict(gae_lambda=-1), dict(train=True, opponent=w)):
        with pytest.raises(ValueError):
            native.batch([1], w, **bad)
    with pytest.raises(ValueError):
        native.batch([1], w * np.nan)
    with pytest.raises(ValueError):
        native.choose(core.RiichiEngine(1, True), 0, w)


def test_restart_and_public_export(tmp_path):
    args = SimpleNamespace(
        output=tmp_path,
        matches=4,
        updates=3,
        threads=1,
        seed=55,
        resume=False,
        gae_lambda=0.1,
        damping=0.01,
        radius=0.06,
        cap=0.5,
    )
    train(args)
    weights = load_policy(tmp_path / "actor.json")
    assert set(json.loads((tmp_path / "actor.json").read_text())) == {
        "version",
        "features",
        "weights",
        "update",
    }
    with pytest.raises(FileExistsError):
        train(args)
    (tmp_path / "latest.json").write_bytes((tmp_path / "updates/0001.json").read_bytes())
    args.threads, args.resume = 2, True
    train(args)
    np.testing.assert_array_equal(weights, load_policy(tmp_path / "actor.json"))
    args.gae_lambda = 0.99
    with pytest.raises(ValueError):
        train(args)


def test_external_event_projection_hides_opponent_tiles_and_metadata():
    start = dict(type="start_kyoku", oya=1, bakaze="E", dora_marker="N", scores=[25000] * 4)
    events = [
        start,
        dict(type="tsumo", actor=1, pai="5mr"),
        dict(type="dahai", actor=1, pai="1m", meta={"q_values": [42]}),
        dict(type="chi", actor=2, target=1, pai="1m", consumed=["2m", "3m"]),
        dict(type="dahai", actor=2, pai="P"),
    ]
    a = project(events, 0, [2, 7], pending=31)
    start["tehais"] = [["hidden"] * 13] * 4
    events[1]["pai"] = "4p"
    events[2]["meta"] = {"q_values": [-87]}
    b = project(events, 0, [2, 7], pending=31)
    assert a == b
    assert a["players"][1]["river"] == [[0, True]]
    assert a["players"][2]["melds"] == [(0, 0, True, 0)]
    assert a["remaining"] == 69
    with pytest.raises(ValueError):
        native.choose_public(a, [(9, 33)], np.zeros(len(FEATURES)))


def test_native_score_is_exact_legal_softmax_gradient():
    gen = np.random.default_rng(97)
    x = gen.normal(0, 0.3, (14, len(FEATURES)))
    w = gen.normal(0, 0.17, len(FEATURES))
    choice, gradient, entropy = native._sample_score(x, w, 810)
    logits = x @ w
    p = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(gradient, x[choice] - p @ x, atol=1e-14)
    np.testing.assert_allclose(entropy, -p @ np.log(p))
    v = gen.normal(size=len(w))

    def log_prob(weights):
        scores = x @ weights
        return scores[choice] - np.logaddexp.reduce(scores)

    numeric = (log_prob(w + v * 1e-6) - log_prob(w - v * 1e-6)) / 2e-6
    assert abs(numeric - v @ gradient) < 1e-8


def test_riichi_timeline_only_includes_subsequent_discards():
    events = [
        dict(type="start_kyoku", oya=0, bakaze="S", dora_marker="N", scores=[25000] * 4),
        dict(type="dahai", actor=0, pai="2s"),
        dict(type="reach", actor=1),
        dict(type="dahai", actor=1, pai="5sr"),
        dict(type="reach_accepted", actor=1),
        dict(type="dahai", actor=2, pai="P"),
    ]
    player = project(events, 0, [])["players"][1]
    assert player["reach_index"] == 0
    assert player["safe"] == [36, 31] and player["ippatsu"] and player["points"] == 24000
    events.append(dict(type="pon", actor=3, target=2, pai="P", consumed=["P", "P"]))
    assert not project(events, 0, [])["players"][1]["ippatsu"]


def test_history_sampling_is_on_policy_for_current_seats_only():
    w = np.zeros(len(FEATURES))
    old = np.linspace(-0.6, 0.6, len(FEATURES))
    seeds = list(range(16))
    batch = native.batch(seeds, w, threads=2, train=True, snapshots=[old])
    assert batch["decisions"] > batch["frozen_decisions"] > 0
    repeated = native.batch(seeds, w, train=True, snapshots=[old])
    np.testing.assert_array_equal(batch["traces"], repeated["traces"])
    np.testing.assert_array_equal(batch["records"], repeated["records"])
    # Every action in a frozen seat has score zero for the learner.
    offset = 0
    found = False
    for record in batch["records"]:
        n = record[0, 6]
        t = batch["traces"][offset : offset + 4 * n, :-1].reshape(n, 4, -1)
        zero = np.all(t == 0, axis=(0, 2))
        assert zero.sum() in (0, 2) and zero[0] == zero[2] and zero[1] == zero[3]
        found |= zero.any()
        offset += 4 * n
    assert found
    with pytest.raises(ValueError):
        native.batch([7], w, snapshots=[old])
    with pytest.raises(ValueError):
        native.batch([7], old, search=False)
    np.testing.assert_array_equal(
        native.batch([3], w, train=True)["records"], native.batch([3], w, train=True, search=False)["records"]
    )


def test_public_adapter_matches_native_actor_on_complete_matches(tmp_path):
    from mahjong.rl.linear_actor import LinearActor

    w = np.random.default_rng(404).normal(size=len(FEATURES))
    path = tmp_path / "actor.json"
    path.write_text(json.dumps(dict(version=1, features=FEATURES, weights=w.tolist())))
    actor = LinearActor(path)
    other = ShantenUkeirePolicy()
    seeds = [13, 127]
    expected = native.batch(seeds, w, threads=2)["records"]
    for i, seed in enumerate(seeds):
        for seat in range(4):
            actor.reset()
            env = MatchEnv(seed=seed, lookahead=False)
            while (d := env.next_decision()) is not None:
                info = env.match.game.observe_info(seat)
                if d.seat == seat:
                    idx = actor.choose(d, info)
                    passed = [sum(1 << t for t in safe) for safe in actor.passed]
                    assert idx == native.choose(env.match.game, seat, w, passed)
                else:
                    actor.observe(d.hand_number, info)
                    idx = other.choose(d)
                env.step(idx)
            assert env.summary()["settlement"]["raw_points"] == expected[i * 4 + seat, :, 1].tolist()


def test_deeper_search_is_opt_in_and_freezes_parent_coefficients(tmp_path):
    from mahjong.rl.linear import DEFENSE

    w = np.random.default_rng(9).normal(scale=0.2, size=len(FEATURES))
    w[DEFENSE:] = 0
    base = native.batch(range(16), w, train=True)
    extended = native.batch(range(16), w, train=True, deep=True)
    np.testing.assert_array_equal(base["records"], extended["records"])
    np.testing.assert_array_equal(base["traces"][:, :DEFENSE], extended["traces"][:, :DEFENSE])
    assert not base["traces"][:, DEFENSE:-1].any()
    assert extended["traces"][:, DEFENSE:-1].any()
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps(dict(version=1, features=FEATURES[:DEFENSE], weights=w[:DEFENSE].tolist())))
    args = SimpleNamespace(
        output=tmp_path,
        matches=10,
        updates=2,
        threads=2,
        seed=111,
        resume=False,
        gae_lambda=0.14,
        damping=0.001,
        radius=0.012,
        cap=0.5,
        initial=parent,
        deep_only=True,
    )
    train(args)
    child = load_policy(tmp_path / "actor.json")
    np.testing.assert_array_equal(child[:DEFENSE], w[:DEFENSE])
    assert child[DEFENSE:].any()
    (tmp_path / "actor.json").unlink()
    args.resume = True
    train(args)
    np.testing.assert_array_equal(child, load_policy(tmp_path / "actor.json"))
