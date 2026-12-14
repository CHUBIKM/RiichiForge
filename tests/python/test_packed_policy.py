"""Model and snapshot guards for FP32 rollout inference."""

import pytest
import torch
from torch import nn
from mahjong.rl.models.fast_inference import PackedPolicy
from mahjong.rl.models.paired import TilePolicy


def mlp():
    return nn.Sequential(
        nn.Linear(124, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 88),
    )


def test_reject_invalid_models():
    with pytest.raises(ValueError, match="FP32 parameters"):
        PackedPolicy(mlp())
    actor = mlp()
    actor[2] = nn.Linear(128, 256)
    with pytest.raises(ValueError, match="124-256"):
        PackedPolicy(actor)
    with pytest.raises(ValueError, match="compact MLP"):
        PackedPolicy(TilePolicy("transformer"))
    residual = TilePolicy("resnet")
    residual.blocks[1].conv2 = nn.Conv2d(64, 64, (1, 3), padding=(0, 0))
    with pytest.raises(ValueError, match="four 8-token"):
        PackedPolicy(residual)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA needed for packed kernels"
)
@pytest.mark.parametrize("kind", ["mlp", "resnet"])
def test_frozen_refresh(kind):
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = (mlp() if kind == "mlp" else TilePolicy(kind)).cuda()
        fn = PackedPolicy(model)
        x = torch.randn(17, 124, device="cuda")
        predict = fn.capture(len(x))
        with pytest.raises(ValueError, match="fixed-shape"):
            predict(x[:1])
        before = predict(x)
        torch.testing.assert_close(before, fn(x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(before, model(x), atol=1e-5, rtol=1e-5)
        pointers = [a.data_ptr() for layer in fn._layers() for a in layer]
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.001)
        frozen = predict(x)
        assert frozen.data_ptr() != before.data_ptr()
        assert torch.equal(frozen, before)
        fn.refresh_(model)
        assert pointers == [a.data_ptr() for layer in fn._layers() for a in layer]
        after = predict(x)
        assert not torch.equal(after, before)
        torch.testing.assert_close(after, model(x), atol=1e-5, rtol=1e-5)
        for bad in (x.half(), x[:, :-1], x[:0], x.cpu()):
            with pytest.raises(ValueError):
                fn(bad)
        with torch.autocast("cuda"), pytest.raises(ValueError):
            fn(x)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
