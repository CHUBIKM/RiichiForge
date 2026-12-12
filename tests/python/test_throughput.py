"""Public CPU transport checks and optional NVIDIA integration tests."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import importlib.util

import numpy as np
import torch
import mahjong_core as core
from mahjong.rl.env import hand_seed
from mahjong.rl.ppo import PPOConfig, PPOTrainer, _deterministic_uniform, pack_rollout
from mahjong.rl.public_policy import save_public_policy, load_public_policy


def jobs(n):
    return [dict(job_id=i, seed=hand_seed(3216, i), dealer=i % 4) for i in range(20, 20 + n)]


def config():
    return PPOConfig(
        device="cuda",
        channels=64,
        blocks=2,
        seed=238,
        epochs=2,
        minibatch_size=256,
        matches_per_update=7,
        num_workers=2,
        envs_per_worker=3,
        tile_head_lr=0.055,
        cuda_tables=True,
        cuda_graph=True,
        cuda_lookahead=True,
        cuda_tensor_core=True,
        cuda_update_graph=True,
        cuda_table_threads=1,
        cuda_pipeline=2,
    )


class TestTransport(unittest.TestCase):
    def test_configuration(self):
        base = config()
        for overrides in (
            dict(cuda_tables=False),
            dict(channels=32),
            dict(amp_dtype="fp16"),
            dict(compile_backbone=True),
            dict(cuda_graph=False),
            dict(style_sampling="balanced"),
            dict(cuda_update_graph=True, cuda_tensor_core=False),
            dict(cuda_pipeline=0),
            dict(cuda_pipeline=2, cuda_table_threads=0),
            dict(cuda_table_threads=-1),
        ):
            with self.assertRaises(ValueError):
                replace(base, **overrides)

    def test_frames(self):
        n = 5
        frame = np.zeros((n, 96), dtype=np.int32)
        stream = jobs(8)

        def play(parts):
            seen = []

            def choose(size, width, offset=0, part=0):
                data = frame[offset : offset + size]
                assert width == int(data[:, 61].max())
                seen.extend(data.copy())
                picks = (data[:, 86].view(np.float32) * data[:, 61]).astype(int)
                selected = np.minimum(picks, data[:, 61] - 1).astype(np.int64)
                return (lambda: selected) if parts > 1 else selected.tolist()

            result = core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame, choose, parts)
            return np.stack(seen), result

        a, s = play(1)
        b, t = play(3)
        self.assertEqual(s, t)
        np.testing.assert_array_equal(a, b)
        job = a[:, 88]
        steps = np.empty(len(a), np.int64)
        for i in range(len(stream)):
            steps[job == i] = np.arange((job == i).sum())
        np.testing.assert_array_equal(
            a[:, 86].view(np.float32), _deterministic_uniform(238, 20 + job, steps)
        )
        self.assertTrue((a[:, 91:] == 0).all())
        with self.assertRaises(ValueError):
            core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame, lambda m, w: [w] * m)
        with self.assertRaises(ValueError):
            core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame[:2], lambda m, w: [0] * m)
        with self.assertRaises(ValueError):
            core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame, lambda m, w: [0] * m, 0)
        for bad in (
            lambda m, w: np.full(m, 1 << 34, dtype=np.int64),
            lambda m, w: np.zeros((m, 1), dtype=np.int64),
        ):
            with self.assertRaises(ValueError):
                core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame, bad)

        def invalid_storage(size, width):
            frame.resize((96, n))
            return [0] * size

        with self.assertRaises(ValueError):
            core.collect_packed_tables(stream, 1, n, 256, 1, 238, frame, invalid_storage)


@unittest.skipUnless(
    torch.cuda.is_available()
    and importlib.util.find_spec("triton") is not None
    and torch.cuda.get_device_capability()[0] >= 8,
    "needs SM80+ CUDA and Triton",
)
class TestAccelerated(unittest.TestCase):
    def test_policy_paths(self):
        from mahjong.rl.cuda_policy import CudaPolicy
        from mahjong.rl.cuda_discard import CudaDiscard

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            with PPOTrainer(config()) as trainer:
                save_public_policy(trainer, path)
                state = torch.get_rng_state()
                load_public_policy(path)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                samples, _ = trainer.collect()
                frames = samples.frames[:17].copy()
            encoder = CudaDiscard()
            self.addCleanup(encoder.close)
            x, a, ctx, mask, _, lens = encoder.expand(torch.tensor(frames, device="cuda"), 32)
            rows = (
                x.cpu().numpy(),
                a.cpu().numpy(),
                ctx.cpu().numpy(),
                lens.cpu().numpy(),
            )
            with CudaPolicy(path, 17, 32, fused=False) as original:
                expected = original.predict(*rows)
                ref = original.host_logits.cpu()
            with CudaPolicy(path, 17, 32) as engine:
                actual = engine.predict(*rows)
                fast = engine.host_logits.cpu()
                torch.testing.assert_close(ref, fast, rtol=0.01, atol=0.002)
                self.assertTrue(torch.isneginf(fast[~mask.cpu()]).all())
                np.testing.assert_array_equal(engine.replay().cpu().numpy(), actual)
                # Padded slots are unspecified. Their flags must not change
                # the best legal tile's features or the chosen action.
                dirty = a.masked_fill(~mask.unsqueeze(-1), 1.0)
                np.testing.assert_array_equal(
                    engine.predict(rows[0], dirty.cpu().numpy(), *rows[2:]), actual
                )
                torch.testing.assert_close(engine.host_logits.cpu(), fast, rtol=0, atol=0)
                torch.testing.assert_close(
                    encoder.tile_features(x, dirty, lens), encoder.tile_features(x, a), rtol=0, atol=0
                )
                np.testing.assert_array_equal(engine.predict(*(v[:2] for v in rows)), actual[:2])
                with self.assertRaises(ValueError):
                    engine.predict(*rows[:3], np.zeros_like(rows[3]))
            with self.assertRaises(RuntimeError):
                engine.predict(*rows)
            with CudaPolicy(path, 17, 32, packed=True) as engine:
                np.testing.assert_array_equal(engine.predict_packed(frames), actual)
            with CudaPolicy(path, 17, 32, packed=True, recheck_margin=100.0) as engine:
                np.testing.assert_array_equal(engine.predict_packed(frames), expected)
                self.assertEqual(engine.rechecks, 17)
                with self.assertRaises(ValueError):
                    engine.replay()
            with CudaPolicy(
                path, 17, 32, packed=True, recheck_margin=100.0, refine_margin=99.0
            ) as engine:
                np.testing.assert_array_equal(engine.predict_packed(frames), expected)
                self.assertEqual(engine.rechecks, 17)
                self.assertEqual(engine.recheck.rechecks, 17)
                self.assertEqual(engine.recheck.recheck.n, 64)
                repeated = np.tile(frames, (3, 1))[:-4]
                np.testing.assert_array_equal(
                    engine.predict_packed_many(repeated, pipeline=3), np.tile(expected, 3)[:-4]
                )
                invalid = repeated.copy()
                invalid[8, 61] = 33
                with self.assertRaises(ValueError):
                    engine.predict_packed_many(invalid, pipeline=3)
                np.testing.assert_array_equal(engine.predict_packed_many(frames, pipeline=1), expected)
            with self.assertRaises(ValueError):
                CudaPolicy(path, 17, 32, recheck_margin=0.0001, refine_margin=0.002)

    def test_compact_scoring_gradient(self):
        from mahjong.rl.models import PolicyNetwork
        from mahjong.rl.models.train_head import forward

        torch.manual_seed(43291)
        actor = PolicyNetwork(channels=64, blocks=2, tile_head=True).cuda()
        with torch.no_grad():
            actor.tile_weight.normal_()
        obs = torch.zeros(67, 64, 34, device="cuda")
        context = torch.randn(67, 16, device="cuda")
        features = torch.randn_like(obs, requires_grad=True)
        for width in (1, 19, 32, 48):
            choices = torch.zeros(67, width, 47, device="cuda")
            choices[:, :, 0] = 1
            choices[:, :, 12:46] = torch.eye(34, device="cuda")[torch.arange(width, device="cuda") % 34]
            mask = torch.rand(67, width, device="cuda") > 0.25
            mask[:, 0] = True
            choices[~mask] = 1
            gradient = torch.randn(67, width, device="cuda")

            def backward(scores):
                actor.zero_grad(set_to_none=True)
                features.grad = None
                scores.backward(gradient)
                return torch.cat(
                    [features.grad.ravel()]
                    + [p.grad.ravel() for p in actor.parameters() if p.grad is not None]
                )

            reference = actor.forward_heads(features, obs, choices, mask, context, compute_value=False)[
                "candidate_logits"
            ]
            optimized = forward(actor, features, obs, choices, mask, context, False)["candidate_logits"]
            torch.testing.assert_close(reference, optimized, rtol=1e-5, atol=1e-5)
            expected = backward(reference)
            actual = backward(optimized)
            self.assertLess(float((expected - actual).norm() / expected.norm()), 1e-5)

    def test_compact_debug_and_gradient(self):
        with PPOTrainer(config()) as trainer:
            samples, _ = trainer.collect()
            tensors = pack_rollout(samples, trainer.device)
            sample = samples[0]
            self.assertIsNotNone(samples.frames)
            sparse = samples[-1:-1510:-2]
            self.assertIsNotNone(samples.frames)
            for j in (0, 511, 512, -1):
                i = -1 - 2 * (j % len(sparse))
                np.testing.assert_array_equal(
                    sparse[j].observation,
                    tensors["obs"][samples._phys(i)].cpu().numpy(),
                )
            phys = samples._phys(0)
            np.testing.assert_array_equal(sample.observation, tensors["obs"][phys].cpu().numpy())
            np.testing.assert_array_equal(
                sample.candidates,
                tensors["candidates"][phys, : len(sample.candidates)].cpu().numpy(),
            )
            sample.old_log_prob += 0.4
            samples[0] = sample
            self.assertIsNone(samples.frames)
            with self.assertRaisesRegex(RuntimeError, "behavior"):
                trainer.update(samples)

    def test_cached_lookahead(self):
        with PPOTrainer(config()) as trainer:
            samples, _ = trainer.collect()
            encoder = trainer._discard_encoder
            f = torch.from_numpy(samples.frames[: samples.size]).cuda()
            cache = encoder.cache_lookahead(f)
            self.assertEqual(cache.shape, (len(f), 34))
            self.assertTrue((cache <= 40).all())
            self.assertTrue((cache[f[:, 87].bitwise_and(32) != 0] == 0).all())
            for width in (24, 32, 48):
                expected = encoder.expand(f, width)
                actual = encoder.expand(f, width, cache)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                encoder.expand(f, 32, cache[:-1])
            with self.assertRaises(ValueError):
                encoder.expand(f, 32, cache.float())
            trainer.update(samples)
            self.assertIs(trainer._update_graph.encoder, encoder)
            self.assertNotIn("obs", trainer._update_graph.batch)

    def test_pipelined_play(self):
        from mahjong.rl.cuda_policy import CudaPolicy

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            with PPOTrainer(config()) as trainer:
                save_public_policy(trainer, path)
            stream = jobs(9)
            with CudaPolicy(path, 7, 32, packed=True, fused=False) as original:
                ref = original.play(stream)
                decisions = original.play_decisions
            with CudaPolicy(path, 7, 32, packed=True, recheck_margin=100.0) as engine:
                with self.assertRaises(ValueError):
                    engine.prepare_play(8)
                actual = engine.play(stream, pipeline=3, buckets=True)
                self.assertEqual(ref, actual)
                self.assertEqual(engine.rechecks, decisions)
                self.assertEqual(engine.play_decisions, decisions)
                self.assertGreaterEqual(engine.play_rows, decisions)
                engine.prepare_play(1)
                self.assertEqual(engine._play_graphs, {})

    def test_film_and_boundaries(self):
        from mahjong.rl.models.fast_conv import FixedStylePolicy
        from mahjong.rl.models import PolicyNetwork

        torch.manual_seed(972)
        actor = PolicyNetwork(channels=64, blocks=3).cuda()
        style = (1.0, 0.8, 1.2)
        plan = FixedStylePolicy(actor, style)
        x = torch.rand(65, 64, 34, device="cuda")
        a = torch.zeros(65, 12, 47, device="cuda")
        a[:, :, 0] = 1
        a[:, :, 12:24] = torch.eye(12, device="cuda")
        mask = torch.ones(65, 12, dtype=torch.bool, device="cuda")
        ctx = torch.randn(65, 16, device="cuda")

        def backward(out):
            actor.zero_grad(set_to_none=True)
            (out["candidate_logits"][:, 0].sum() + out["value"].sum()).backward()
            return torch.cat([p.grad.ravel() for p in actor.parameters() if p.grad is not None])

        with torch.backends.cudnn.flags(
            enabled=True, deterministic=True, benchmark=False, allow_tf32=False
        ):
            control = actor(
                x,
                torch.tensor(style, device="cuda").expand(65, 3),
                a,
                mask,
                ctx,
                compute_aux=False,
            )
            fast = plan(x, a, mask, ctx)
            g = backward(control)
            h = backward(fast)
            self.assertGreater(float(torch.cosine_similarity(g, h, 0)), 0.999)
            self.assertLess(float((g - h).norm() / g.norm()), 0.03)
        with torch.no_grad():
            before = plan(x, a, mask, ctx)["value"]
            x[32].fill_(100.0)
            after = plan(x, a, mask, ctx)["value"]
            before[32] = after[32]
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_persistent_refresh_and_partial_blocks(self):
        from mahjong.rl.models.fast_conv import FixedStylePolicy, forward
        from mahjong.rl.models import PolicyNetwork

        torch.manual_seed(977)
        actor = PolicyNetwork(channels=64, blocks=3).cuda()
        plan = FixedStylePolicy(actor, (1.0, 0.8, 1.2))
        self.addCleanup(plan.close)
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        x = torch.randn(2 * sms + 5, 64, 34, device="cuda")
        with torch.no_grad():
            for n in (1, sms, sms + 1, 2 * sms, 2 * sms + 1, 2 * sms + 5):
                torch.testing.assert_close(
                    plan.frozen_features(x[:n]), forward(plan.params, x[:n]), rtol=0, atol=0
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = plan.frozen_features(x)
            graph.replay()
            before = output.clone()
            actor.backbone.blocks[-1].style_fc.bias.add_(0.25)
            actor.backbone.input.weight.mul_(0.75)
            plan.refresh()
            graph.replay()
            torch.testing.assert_close(output, forward(plan.params, x), rtol=0, atol=0)
            self.assertFalse(torch.equal(before, output))
            graph.reset()


if __name__ == "__main__":
    unittest.main()
