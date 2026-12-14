"""Exercise padding, odd batches, residual fusion and last-block omission on the GPU."""

import torch
from mahjong.rl.models.short_ops import ops
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.models.fast_inference import PackedPolicy


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(996122)
    device = torch.device("cuda", torch.cuda.current_device())
    launch = ops(device)
    model = TilePolicy("resnet").eval().to(device)
    policy = PackedPolicy(model)
    for n in (1, 3, 17, 257, 512):
        h = torch.randn(n, 8, 64, device=device)
        z = torch.randn_like(h)
        expected = (h + 0.5 * z).relu()
        window = h.new_empty(n, 8, 192)
        out = h.clone()
        launch.call("residual_window8", n, out, z, window)
        padded = torch.nn.functional.pad(expected, (0, 0, 1, 1))
        ref = torch.cat([padded[:, k : k + 8, :] for k in range(3)], -1)
        assert torch.equal(expected, out) and torch.equal(ref, window)
        launch.call("residual_window8", n, h, z, None)
        assert torch.equal(expected, h)
        x = torch.randn(n, 124, device=device)
        actual = policy(x)
        torch.testing.assert_close(actual, model(x), atol=1e-5, rtol=1e-5)
        print(n, "validated all feature, boundary and residual outputs", flush=True)
    try:
        launch.call("residual_window8", n, h, z, window[:1])
        raise AssertionError("short buffer was not rejected")
    except ValueError:
        pass
    torch.cuda.synchronize()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
