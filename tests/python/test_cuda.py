"""Run on an allocated GPU. CPU-only installations still test deferred input guards."""

import numpy as np
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import mahjong_core as core
from mahjong.rl.ppo import PPOConfig, PPOTrainer

gpu = unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")


class CudaTest(unittest.TestCase):
    def test_cpu_configs_and_transport_guards(self):
        for kw in (
            dict(cuda_lookahead=True),
            dict(cuda_graph=True),
            dict(cuda_tables=True, device="cuda"),
            dict(cuda_tail_graphs=2),
            dict(cuda_tail_graphs=129, cuda_graph=True, device="cuda"),
            dict(cuda_graph=True, device="cuda", global_critic=True),
            dict(cuda_lookahead=True, device="cuda", three_player=True),
            dict(cuda_lookahead=True, device="cuda", lookahead=False),
        ):
            with self.assertRaises(ValueError):
                PPOConfig(**kw)
        out = np.zeros((34, 64), np.float32)
        game = core.RiichiEngine(7)
        game.get_obs_matrix(out, 0, True, defer_lookahead=True)
        assert out[:, 48].sum() == 14
        np.testing.assert_array_equal(out[:, 48], out[:, :4].sum(1))
        assert np.all(out[:, 49] >= out[:, 48]) and out[:, 49].sum() == 15
        with self.assertRaises(ValueError):
            game.get_obs_matrix(out, 0, False, defer_lookahead=True)
        with self.assertRaises(ValueError):
            core.RiichiEngine(7, True).get_obs_matrix(out, 0, True, defer_lookahead=True)

    def test_native_public_producer_matches_reference(self):
        from mahjong.rl.env import MatchEnv

        # Uneven job count exercises lane recycling and late, partial batches.
        jobs = [dict(seed=91401 + i, dealer=i % 4, job_id=i + 100) for i in range(9)]
        envs = {
            j["job_id"]: MatchEnv(j["seed"], dealer=j["dealer"], defer_lookahead=True, compute_analysis=False)
            for j in jobs
        }
        seen = {k: 0 for k in envs}
        rng = np.random.default_rng(4)

        def infer(n, width, obs, context, candidates, meta):
            choices = []
            for row, (job, seat, seq, hand, size) in enumerate(meta[:n]):
                env = envs[job]
                d = env.next_decision()
                self.assertEqual((seat, seq, hand, size), (d.seat, seen[job], d.hand_number, len(d.actions)))
                np.testing.assert_array_equal(obs[row], d.observation)
                np.testing.assert_array_equal(context[row], d.context)
                np.testing.assert_array_equal(candidates[row, :size], d.candidates)
                self.assertFalse(candidates[row, size:].any())
                seen[job] += 1
                idx = int(rng.integers(size))
                env.step(idx)
                choices.append(idx)
            self.assertEqual(width, max(meta[:n, 4]))
            return choices

        results = core.collect_cuda_tables(jobs, 2, 3, 256, infer)
        for j, env in envs.items():
            self.assertIsNone(env.next_decision())
            self.assertEqual(results[j], env.summary())
        with self.assertRaises(ValueError):
            core.collect_cuda_tables(jobs, 1, 2, 256, lambda n, *_: [48] * n)

    def test_tile_head_is_zero_initialized_and_public(self):
        from mahjong.rl.public_policy import load_public_policy, save_public_policy
        from mahjong.rl.models import PolicyNetwork
        from mahjong.rl.models.tile_features import reference

        torch.set_num_threads(1)
        torch.manual_seed(12)
        original = PolicyNetwork(channels=8, blocks=1)
        cfg = PPOConfig(seed=12, channels=8, blocks=1, tile_head_lr=0.055, fp32_projection=True)
        with PPOTrainer(cfg) as trainer, TemporaryDirectory() as tmp:
            game = core.RiichiEngine(112)
            from mahjong.rl.actions import candidate_features

            x = np.empty((34, 64), np.float32)
            game.get_obs_matrix(x, 0)
            obs = torch.from_numpy(x.T.copy()).unsqueeze(0)
            a = torch.from_numpy(candidate_features(game.legal_turn_actions())).unsqueeze(0)
            mask = torch.ones(a.shape[:2], dtype=torch.bool)
            args = (obs, torch.ones((1, 3)), a, mask)
            scores = trainer.public_model(*args)["candidate_logits"]
            torch.testing.assert_close(scores, original(*args)["candidate_logits"], rtol=0, atol=0)
            scores[0, 0].backward()
            torch.testing.assert_close(trainer.public_model.tile_weight.grad, reference(obs, a)[0, 0])
            with torch.no_grad():
                trainer.public_model.tile_weight[3] = 1
            path = Path(tmp) / "tile.pt"
            save_public_policy(trainer, path)
            loaded, info = load_public_policy(path)
            assert info["config"]["tile_head"]
            assert loaded.heads.fp32_projection == cfg.fp32_projection
            torch.testing.assert_close(
                loaded(*args)["candidate_logits"], trainer.public_model(*args)["candidate_logits"]
            )
            self.assertEqual(set(info["model"]), set(trainer.public_model.state_dict()))

    def test_masked_candidate_cannot_set_best_progress(self):
        from mahjong.rl.models import PolicyNetwork

        net = PolicyNetwork(channels=4, blocks=1, tile_head=True).eval()
        with torch.no_grad():
            net.tile_weight.fill_(1)
        obs = torch.zeros(1, 64, 34)
        obs[0, 48, 1] = 1.0
        obs[0, 50, 0] = 1.0
        candidates = torch.zeros(1, 2, 47)
        candidates[0, 0, 0] = candidates[0, 0, 12] = 1
        mask = torch.tensor([[True, False]])
        before = net(obs, torch.ones(1, 3), candidates, mask)["candidate_logits"]
        candidates[0, 1, 0] = candidates[0, 1, 13] = 1
        after = net(obs, torch.ones(1, 3), candidates, mask)["candidate_logits"]
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    @gpu
    def test_cuda_gae_interleaved_complete_seats(self):
        from mahjong.rl.cuda_discard import CudaDiscard
        from mahjong.rl.ppo import compute_gae

        encoder = CudaDiscard()
        self.addCleanup(encoder.close)
        rng = np.random.default_rng(704)
        sizes = np.array([1, 19, 350, 2, 700, 3, 126] * 9)
        n = sizes.sum()
        rewards = rng.normal(size=n).astype(np.float32)
        values = rng.normal(size=n).astype(np.float32)
        order = rng.permutation(n)
        for gamma, lam in [(1.0, 0.95), (0.994, 0.77), (1.0, 1.0), (0.0, 0.0)]:
            out = encoder.seat_gae(rewards, values, order, sizes, gamma, lam)
            for index in np.split(order, np.cumsum(sizes)[:-1]):
                terminal = np.zeros(len(index), bool)
                terminal[-1] = True
                expected = compute_gae(rewards[index], values[index], terminal, gamma, lam)
                np.testing.assert_array_equal(out[:, index], np.stack(expected))
        with self.assertRaises(ValueError):
            encoder.seat_gae(rewards, values, order * 0, sizes, 1.0, 0.95)

    @gpu
    def test_cuda_feature_branch_and_clipped_update(self):
        from mahjong.rl.models.tile_features import reference, action_features
        from mahjong.rl.public_policy import load_public_policy, save_public_policy

        cfg = PPOConfig(
            seed=911,
            channels=8,
            blocks=1,
            device="cuda",
            cuda_tables=True,
            cuda_graph=True,
            cuda_lookahead=True,
            tile_head_lr=0.055,
            matches_per_update=8,
            num_workers=2,
            envs_per_worker=3,
            minibatch_size=512,
            epochs=1,
        )
        with PPOTrainer(cfg) as trainer, TemporaryDirectory() as tmp:
            buf, _ = trainer.collect()
            obs = torch.from_numpy(buf.obs[:257]).cuda()
            a = torch.from_numpy(buf.candidates[:257]).cuda()
            phi = action_features(obs, a)
            torch.testing.assert_close(phi.cpu(), reference(obs.cpu(), a.cpu()), rtol=0, atol=0)
            metrics = trainer.update(buf)
            self.assertLess(metrics["behavior_log_prob_max_error"], 1e-4)
            self.assertGreater(trainer.public_model.tile_weight.abs().sum().item(), 0)
            save_public_policy(trainer, Path(tmp) / "actor.pt")
            actor, _ = load_public_policy(Path(tmp) / "actor.pt")
            torch.testing.assert_close(actor.tile_weight, trainer.public_model.tile_weight.detach().cpu())
            self.assertGreater(trainer.graph_decisions, 0)

    @gpu
    def test_cuda_learner_correlated_and_degenerate_features(self):
        from mahjong.rl.cuda_learner import CudaLearner
        from mahjong.rl.linear import natural_step

        cuda = CudaLearner()
        for n, width in [(33, 2), (73, 53), (2048, 239), (12, 239), (100, 14)]:
            x = np.random.default_rng(n).normal(size=(n, width))
            if width > 2:
                x[:, 0] = x[:, 1]
                x[:, 2] = 0
            args = (x, n * 15, 0.0004, 0.02, 0.5)
            a, kl = natural_step(*args)
            b, k2 = cuda.step(*args)
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-8)
            assert abs(kl - k2) < 1e-10

    @gpu
    def test_cuda_public_bucket_and_bit_masks(self):
        from mahjong.rl.cuda_discard import CudaDiscard

        kernel = CudaDiscard()
        try:
            x = np.empty((257, 34, 64), np.float32)
            y = np.empty_like(x)
            masks = []
            for i in range(len(x)):
                g = core.RiichiEngine(8100 + i)
                g.get_obs_matrix(x[i], 0, True, True)
                g.get_obs_matrix(y[i], 0)
                masks.append(g.get_improving_masks(0))
            rows = torch.from_numpy(x.transpose(0, 2, 1).copy()).cuda()
            detail = kernel.encode_(rows, detail=True).cpu().numpy()
            np.testing.assert_array_equal(rows.cpu().numpy(), y.transpose(0, 2, 1))
            bits = detail[:, :, 2].view(np.uint32).astype(np.uint64) | (
                detail[:, :, 3].view(np.uint32).astype(np.uint64) << 32
            )
            np.testing.assert_array_equal(masks, bits)
            with self.assertRaises(ValueError):
                kernel.encode_(rows.half())
        finally:
            kernel.close()

    @gpu
    def test_graph_sampler_and_checkpoint(self):
        # Compare weights bit-for-bit only with deterministic convolution backward.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            self._graph_checkpoint()

    def _graph_checkpoint(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        from dataclasses import replace

        cfg = PPOConfig(
            seed=2140,
            device="cuda",
            channels=8,
            blocks=1,
            num_workers=2,
            envs_per_worker=2,
            matches_per_update=8,
            epochs=1,
            minibatch_size=512,
        )
        with PPOTrainer(cfg) as baseline:
            _, first = baseline.train_update()
            expected = baseline.public_model.state_dict()
        path = tmp_path / "graph.pt"
        with PPOTrainer(
            replace(cfg, cuda_lookahead=True, cuda_graph=True, cuda_tables=True, cuda_tail_graphs=4)
        ) as trainer:
            _, actual = trainer.train_update()
            assert trainer.graph_decisions > 0 and first == actual
            for name, v in trainer.public_model.state_dict().items():
                torch.testing.assert_close(v, expected[name], rtol=0, atol=0)
            trainer.save_checkpoint(path)
            _, continued = trainer.train_update()
        with PPOTrainer.load_checkpoint(path) as restored:
            _, replayed = restored.train_update()
            assert replayed == continued


if __name__ == "__main__":
    unittest.main()
