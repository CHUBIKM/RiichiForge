"""Device backend boundaries. Full-size differential coverage is in bench/gpu/."""

from dataclasses import replace
import importlib.util
import math
import unittest

import torch
from mahjong.rl.cuda_arena import CudaArena
from mahjong.rl.device_ppo import config, ArenaPPO


class ConfigTests(unittest.TestCase):
    def test_mahjax_profile_is_opt_in(self):
        from mahjong_core import MatchEngine, RiichiEngine

        self.assertEqual(MatchEngine(rules="mahjax_red_4p").game.player_count, 4)
        self.assertEqual(RiichiEngine(rules="mahjax_red_4p").player_count, 4)
        for cls in (MatchEngine, RiichiEngine):
            with self.assertRaises(ValueError):
                cls(three_player=True, rules="mahjax_red_4p")
            with self.assertRaises(ValueError):
                cls(rules="typo")
        with self.assertRaises(ValueError):
            CudaArena(2, rules="typo")

    def test_invalid_layout_requires_no_driver(self):
        for n, threads in [(0, 64), (65537, 64), (5, 193)]:
            with self.assertRaises(ValueError):
                CudaArena(n, threads=threads)
        for options in [
            dict(limit=0),
            dict(chunk=-1),
            dict(limit=8, chunk=9),
            dict(chunk=64, max_rows=2048),
            dict(chunk=0, max_rows=0),
        ]:
            with self.assertRaises(ValueError):
                ArenaPPO(config(matches=5), **options)
        with self.assertRaises(ValueError):
            ArenaPPO(replace(config(), verify_behavior_prob=False))


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA + Triton required"
)
class GpuTests(unittest.TestCase):
    def test_mahjax_id_protocol(self):
        with CudaArena(11, rules="mahjax_red_4p") as arena:
            arena.reset(124, policy=False)
            mask = arena.legal_action_mask()
            self.assertEqual(mask.shape, (11, 87))
            self.assertTrue(mask[:, 71].all())
            self.assertFalse(mask[:, 86].any())
            self.assertTrue(torch.equal(mask.sum(1), arena.frames[:, 61]))
            draw = torch.full((11,), 71, device="cuda", dtype=torch.int64)
            result = arena.step_ids(draw).clone()
            arena.reset(124, policy=False)
            self.assertTrue(torch.equal(arena.step(mask[:, :71].sum(1)), result))
            draw[0] = 86
            draw[1] = (1 << 35) + 71
            arena.step_ids(draw)
            self.assertTrue((arena.stats()[:2, 0] == 7).all())

    def test_mahjax_checkpoint(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "device.pt"
            with ArenaPPO(config(8, 512, blocks=2), rules="mahjax_red_4p") as model:
                model.save(path)
            with ArenaPPO.load(path) as model:
                self.assertEqual(model.arena.rules, "mahjax_red_4p")

    def test_reset_actions_and_seat_isolation(self):
        with CudaArena(11) as arena:
            record = arena.reset(251).clone()
            self.assertTrue((record[:, 61] >= 2).all())
            self.assertEqual(record.dtype, torch.int32)
            with self.assertRaises(ValueError):
                arena.step(torch.zeros(10, device="cuda", dtype=torch.int64))
            with self.assertRaises(ValueError):
                arena.reset(
                    251,
                    deck=torch.zeros(11, 136, dtype=torch.int8, device="cuda"),
                    dealer=torch.zeros(11, dtype=torch.int32, device="cuda"),
                )
            actions = torch.zeros(11, dtype=torch.int64, device="cuda")
            arena.step(actions)
            after = arena.frames.clone()
            self.assertTrue(torch.equal(arena.reset(251), record))
            actions[3] = 1 << 35
            arena.step(actions)
            self.assertEqual(arena.stats()[3, 0].item(), 7)
            self.assertTrue(torch.equal(arena.frames[:3], after[:3]))
            self.assertTrue(torch.equal(arena.frames[4:], after[4:]))
            self.assertTrue(torch.equal(arena.reset(251), record))
        with self.assertRaises(RuntimeError):
            arena.step(actions)

    def test_active_rows_and_gated_adam(self):
        cfg = config(9, 512, blocks=2)
        with ArenaPPO(cfg, limit=2048, chunk=0, max_rows=14336) as m:
            b = m.collect()
            self.assertTrue(b["ok"])
            self.assertTrue(b["valid"].is_cuda)
            self.assertTrue(all(x.is_cuda for x in b.values() if torch.is_tensor(x)))
            n = b["valid"].sum().item()
            self.assertTrue((b["advantages"][~b["valid"]] == 0).all())
            self.assertTrue((b["stats"][:, 6:10].sum(1) == 100000).all())
            with self.assertRaises(RuntimeError):
                m.collect()
            self.assertTrue(m.enqueue_update().is_cuda)
            with self.assertRaises(RuntimeError):
                m.enqueue_update()
            r = m.finish_update()
            self.assertEqual(r["optimizer_steps"], 2 * math.ceil(n / 512))
            self.assertEqual(r["decisions"], n)
            self.assertFalse(r["early_stop_kl"])
            with self.assertRaises(RuntimeError):
                m.update()
            b = m.collect()
            initial = [x.detach().clone() for x in m.trainer.model.parameters()]
            b["old_log_prob"][2] += 1
            with self.assertRaisesRegex(RuntimeError, "behavior"):
                m.update()
            for x, v in zip(m.trainer.model.parameters(), initial):
                torch.testing.assert_close(x, v, rtol=0, atol=0)
            for value in m.trainer.optimizer.state.values():
                self.assertEqual(int(value["step"]), r["optimizer_steps"])


if __name__ == "__main__":
    unittest.main()
