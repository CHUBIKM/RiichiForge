"""Contract tests for the public vector API. No CUDA dependency on the CPU path."""

import numpy as np
import pytest

import riichiforge as rf


def first(info):
    return info["legal_action_mask"].argmax(1).astype(np.int64)


def deck(n):
    return np.tile(
        np.repeat(
            np.arange(37, dtype=np.int8),
            [3 if i in (4, 13, 22) else 4 if i < 34 else 1 for i in range(37)],
        ),
        (n, 1),
    )


def test_reset_isolation_snapshot_and_validation():
    with rf.make("red_4p", num_envs=3) as v:
        obs, info = v.reset(7)
        assert obs["hand"].shape == (3, 37) and obs["hand"].sum() == 42
        assert not obs["frame"][:, [86, 88]].any()
        assert info["legal_action_mask"].shape == (3, 87)
        assert info["legal_action_mask"][:, 71].all()
        saved = v.snapshot()
        before = obs["frame"].copy()
        step = v.step(first(info))
        assert np.array_equal(obs["frame"], before)
        obs["frame"][:] = 0
        np.testing.assert_array_equal(v.restore(saved)[0]["frame"], before)
        again = v.step(first(info))
        np.testing.assert_array_equal(step[0]["frame"], again[0]["frame"])
        changed, _ = v.reset(mask=np.array([True, False, False]))
        assert not np.array_equal(changed["frame"][0], before[0])
        np.testing.assert_array_equal(changed["frame"][1:], again[0]["frame"][1:])
        v.restore(saved)
        for actions in (np.array([1] * 3, np.int32), np.array([2] * 4), np.array([2.0] * 3)):
            with pytest.raises(ValueError):
                v.step(actions)
        invalid = deck(3)
        invalid[1, 0] = 34
        with pytest.raises(ValueError):
            v.reset(3, deck=invalid)
        with pytest.raises(ValueError):
            v.reset(3, dealer=np.array([0, 7, 2], np.int32))
        np.testing.assert_array_equal(v.observe()[0]["frame"], before)
        with rf.make(num_envs=3) as other:
            with pytest.raises(ValueError):
                other.restore(saved)
        o, _ = v.reset(42, deck=deck(3), dealer=np.arange(3, dtype=np.int32))
        np.testing.assert_array_equal(o["current_player"], np.arange(3))
        priv = v.observe_privileged()
        assert priv["hands"].shape == (3, 4, 37)
        np.testing.assert_array_equal(priv["hands"][range(3), range(3)], o["hand"])
        assert (priv["live_counts"].sum(1) == 69).all()
    with pytest.raises(RuntimeError):
        v.observe()


def test_unchanged_observation_when_opponents_hidden_tiles_change():
    a = deck(1)
    b = a.copy()
    # Hand 0 uses deck[84:97], and tile 83 is its first draw.
    b[:, [98, 115]] = a[:, [115, 98]]
    with rf.make() as v:
        o, info = v.reset(42, deck=a)
        hidden = v.observe_privileged()
        q, next_info = v.reset(42, deck=b)
        assert not np.array_equal(v.observe_privileged()["hands"], hidden["hands"])
        for k in o:
            np.testing.assert_array_equal(o[k], q[k])
        np.testing.assert_array_equal(info["legal_action_mask"], next_info["legal_action_mask"])


def test_illegal_limit_same_step_reset_and_terminal_freeze():
    with rf.make(num_envs=3, max_steps=2, auto_reset=True) as v:
        _, i = v.reset(917)
        a = first(i)
        a[:2] = [2**40 + 71, 86]
        o, r, t, u, i = v.step(a)
        np.testing.assert_array_equal(i["error"], [7, 7, 0])
        np.testing.assert_array_equal(u, [True, True, False])
        assert not r.any() and not t.any() and not i["valid"][0]
        assert (o["hand"][:2].sum(1) == 14).all()
        _, _, _, u, i = v.step(first(i))
        np.testing.assert_array_equal(u, [False, False, True])
        np.testing.assert_array_equal(i["error"], [0, 0, 13])
        assert i["valid"].all()
    with rf.make(num_envs=2) as v:
        _, _, t, u, info = v.step(np.array([-1, 86], np.int64))
        assert u.all() and not t.any() and not info["legal_action_mask"].any()
        _, r, _, u, info = v.step(np.array([71, 71], np.int64))
        assert u.all() and not info["valid"].any() and not r.any()


@pytest.mark.parametrize("rules", ["mahjong_soul", "mahjax_red_4p"])
@pytest.mark.parametrize("length", ["single", "east", "half"])
def test_complete_games_and_score_conservation(rules, length):
    with rf.make(rules, num_envs=6, round_mode=length) as v:
        obs, info = v.reset(124)
        total = np.zeros((6, 4))
        for tick in range(2400):
            if tick in (0, 1, 7, 20):
                p = v.policy_inputs()
                for i, row in enumerate(info["legal_action_mask"]):
                    np.testing.assert_array_equal(
                        p["action_ids"][i, p["mask"][i]], np.flatnonzero(row)
                    )
            obs, r, t, u, info = v.step(first(info))
            assert not u.any()
            total += r
            if t.all():
                break
        assert t.all()
        assert (info["hands"] == 1).all() if length == "single" else (info["hands"] >= 4).all()
        np.testing.assert_array_equal(total * 100 + 25000, obs["scores"])
        assert (obs["scores"].sum(1) == 100000).all()
        assert not info["legal_action_mask"].any()
        assert (obs["current_player"] == -1).all()
        _, r, t, u, i = v.step(first(info))
        assert t.all() and not u.any() and not r.any() and not i["valid"].any()


def test_rank_reward_autoreset_reproducible_and_does_not_mix_episodes():
    with rf.make(num_envs=8, round_mode="single", auto_reset=True, reward="rank") as env:
        _, info = env.reset(3)
        counts = np.zeros(8)
        for _ in range(260):
            o, r, t, u, info = env.step(first(info))
            assert not u.any()
            counts += t
            assert not r[~t].any()
            np.testing.assert_allclose(r[t], (3 - 2 * info["ranks"][t]) / 3, rtol=1e-6)
            assert (o["scores"][t] == 25000).all()
            assert (o["hand"][t].sum(1) == 14).all()
            assert info["legal_action_mask"].any(axis=1).all()
        assert (counts >= 2).all()


def test_red_chi_features_are_distinct():
    from mahjong.rl.actions import candidate_features

    g = rf.MatchEngine(seed=43, rules="mahjax_red_4p").game
    d = next(
        a
        for a in g.legal_turn_actions()
        if a.kind == rf.TurnActionKind.DISCARD and a.tile.type == 21
    )
    assert g.apply_turn_action(0, d)
    chi = [a for a in g.legal_reactions(1) if a.kind == rf.ReactionKind.CHI and a.chi_start == 20]
    assert len(chi) == 2
    x = candidate_features(chi, g.observe_info(1)["pending_tile"])
    assert np.array_equal(x[:, 46], [int(a.use_red) for a in chi])
    assert not np.array_equal(*x)


def test_gpu_matches_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from pathlib import Path
    import runpy

    runpy.run_path(str(Path(__file__).with_name("vector_parity.py")))["check"]()


def test_deployment_contract_and_evaluation(tmp_path):
    import torch
    from types import SimpleNamespace
    from mahjong.rl.ppo import PPOTrainer, PPOConfig
    from mahjong.rl.evaluate import evaluate
    from mahjong.rl.public_policy import save_public_policy, load_public_policy

    torch.set_num_threads(1)
    trainer = PPOTrainer(PPOConfig(channels=16, blocks=2))
    path = tmp_path / "test.pt"
    trainer.rules = "mahjax_red_4p"
    save_public_policy(trainer, path)
    actor, artifact = load_public_policy(path, expected_rules=trainer.rules)
    assert artifact["environment"]["actions"] == "staged-87"
    assert artifact["environment"]["features"] == 2
    with pytest.raises(ValueError):
        load_public_policy(path, expected_rules="mahjong_soul")
    evaluated = evaluate(
        SimpleNamespace(
            public_model=actor,
            config=SimpleNamespace(**artifact["config"]),
            rules=artifact["environment"]["rules"],
        ),
        [1099],
    )
    assert evaluated["rules"] == trainer.rules
    assert evaluated["results"][0]["learner_decisions"] > 0
    assert sum(evaluated["results"][0]["settlement"]["raw_points"]) == 100000
    artifact["environment"]["features"] = 1
    torch.save(artifact, path)
    with pytest.raises(ValueError):
        load_public_policy(path)
    artifact.pop("environment")
    artifact["version"] = 1
    torch.save(artifact, path)
    with pytest.warns(UserWarning, match="lacks rule metadata"):
        _, legacy = load_public_policy(path)
    assert legacy["environment"]["rules"] == "mahjong_soul"
