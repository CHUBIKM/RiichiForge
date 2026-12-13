"""CPU invariants for the two paired backbones and their timing records."""

from pathlib import Path
import runpy
import pytest
import torch
from mahjong.rl.models.paired import TilePolicy

audit = runpy.run_path(str(Path(__file__).resolve().parents[2] / "bench/deep/audit.py"))


@pytest.mark.parametrize("kind,expected", [("resnet", 207960), ("transformer", 209688)])
def test_paired_output_gradient_and_sample_independence(kind, expected):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(703)
        m = TilePolicy(kind)
        assert sum(p.numel() for p in m.parameters()) == expected
        x = torch.randn(4, 124)
        out = m(x)
        assert out.shape == (4, 88)
        torch.testing.assert_close(out[:2], m(x[:2]), atol=3.0e-6, rtol=1.0e-5)
        out.square().mean().backward()
        for p in m.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        with pytest.raises(ValueError):
            m(x[:, :123])


def test_experiments_cover_both_networks():
    report = audit["audit"]()
    for kind in audit["KINDS"]:
        for n in audit["SIZES"]:
            group = report[kind][str(n)]
            assert group["replay"]["win_rate"] > 0.80
            assert min(group["e2e"][k + "_win"] for k in ("cuda", "jax")) > 0.80


@pytest.mark.parametrize(
    "field,value",
    [
        ("learn_s", 0),
        ("collect_s", float("nan")),
        ("logp_error", 0.3),
        ("optimizer_steps", 13),
        ("steps", 12),
    ],
)
def test_reject_invalid_work(field, value):
    d = audit["read"](audit["DATA"] / "resnet/train-512.json")
    d["trials"][1]["cuda"][field] = value
    with pytest.raises(AssertionError):
        audit["check_train"](d)


def test_reject_nonmatching_replay():
    d = audit["read"](audit["DATA"] / "transformer/score-512.json")
    ref = audit["read"](audit["REF"] / "inference-512.json")
    d["measurements"][2]["input"] = "0" * 64
    with pytest.raises(AssertionError):
        audit["check_score"](d, ref)


def test_warmup_excluded():
    d = audit["read"](audit["DATA"] / "transformer/train-512.json")
    result = audit["check_train"](d)
    d["trials"][0]["shared"]["jax_s"] *= 100.0
    assert result == audit["check_train"](d)


def test_mismatched_specialization_rejected():
    folder = audit["DATA"] / "resnet"
    baseline = audit["read"](folder / "train-512.json")
    specialized = audit["read"](folder / "special-512.json")
    specialized["permutation"] = "0" * 64
    with pytest.raises(AssertionError):
        audit["check_special"](baseline, specialized)


def test_moments_are_not_reset_during_live_training():
    folder = audit["DATA"] / "transformer"
    baseline = audit["read"](folder / "train-512.json")
    live = audit["read"](folder / "live-512.json")
    live["runs"][2]["adam_step"] = live["runs"][2]["steps"]
    with pytest.raises(AssertionError):
        audit["check_live"](live, baseline)
