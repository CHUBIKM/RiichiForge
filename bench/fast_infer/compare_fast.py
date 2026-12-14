"""Use the original open-call measurement protocol, changing only inference."""

import argparse
from pathlib import Path

from compare import inference, make_pair
from train import run
from mahjong.rl.models.fast_inference import PackedPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["mlp", "resnet", "transformer"])
    parser.add_argument("n", type=int, choices=[512, 4096, 8192])
    parser.add_argument("--root", type=Path, default=Path("open"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--mode", choices=["both", "inference", "train"], default="both"
    )
    a = parser.parse_args()
    a.dest = a.root / a.kind
    folder = a.out / a.kind
    folder.mkdir(exist_ok=True, parents=True)
    a.seed = 79231
    a.repeat = 5
    a.special = a.kind != "mlp"
    a.norm = a.kind == "transformer"
    factory = None if a.norm else PackedPolicy
    if a.mode != "train":
        inference(
            a.dest,
            a.kind,
            a.n,
            folder / f"infer-{a.n}.json",
            inference_factory=factory,
        )
    if a.mode != "inference":
        from ppo import torch

        torch.cuda.empty_cache()
        run(
            a,
            output=folder / f"train-{a.n}.json",
            policy_setup=make_pair,
            fused_transformer=a.norm,
            inference_factory=factory,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
