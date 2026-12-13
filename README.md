# RiichiForge

**Run riichi mahjong on CPU or keep thousands of self-play tables and PPO updates on an NVIDIA GPU.** The CPU and CUDA engines share C++20 rules and scoring. Python exposes the same four-player decision loop on both devices.

[简体中文](README.zh-CN.md) · [Vector API v1](docs/vector-env.md) · [Performance](docs/performance.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md)

**v0.6.1** · [MIT license](LICENSE) · [Third-party software](THIRD_PARTY.md) · [Tenhou data use](docs/data-usage.md)

## Start on CPU

Use Python 3.10+, a C++20 compiler and CMake 3.20+. The CPU example only needs the native extension and NumPy. The commands below use a Unix shell.

```bash
git clone --branch v0.6.1 https://github.com/CHUBIKM/RiichiForge.git
cd RiichiForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/first_match.py --seed 42
```

Expected result for this seed, with points and one-based ranks in seat order

```text
hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]
```

## Step 32 tables

```python
import riichiforge as rf

with rf.make("red_4p", device="cpu", num_envs=32,
             round_mode="half", auto_reset=True, reward="rank") as env:
    obs, info = env.reset(seed=42)
    for _ in range(128):
        mask = info["legal_action_mask"]
        actions = mask.argmax(axis=1)
        obs, rewards, terminated, truncated, info = env.step(actions)
```

The example picks the first legal action at each table. The mask has shape `[32, 87]`. For CUDA, set `device="cuda"` and use `mask.long().argmax(dim=1)`. Try the [runnable example](examples/vector_env.py) for random legal actions and snapshot/restore.

| Task | Entry point |
|---|---|
| Four-player red fives, automatic hand transitions | `rf.make("red_4p")` |
| Four-player Mahjong Soul profile | `rf.make("mahjong_soul")` |
| Three-player games on CPU | `rf.MatchEngine(three_player=True)` |
| Explicit initial walls, per-table resets, rewards and private training features | [Vector API contract](docs/vector-env.md) |

The vector API uses global action IDs. The lower-level match engine uses turn and reaction candidates. The two numbering schemes differ. With auto-reset enabled, terminal results describe the outgoing game while the returned observation belongs to the new game.

## Train on GPU

Use Linux, CUDA-enabled PyTorch, Triton and NVRTC. Follow the [tested setup](docs/benchmarks.md) for the GPU stack. Run the following from the checkout with a fresh output directory.

```bash
python -m pip install '.[rl]'
python examples/vector_env.py --device cuda
python -m mahjong.rl.train_device --rules mahjax_red_4p --matches 256 --minibatch 1024 --updates 1 --output artifacts/gpu-demo
python -m mahjong.rl.train_device --resume artifacts/gpu-demo/latest.pt --updates 1 --output artifacts/gpu-demo
```

This command trains the existing residual policy and writes checkpoints, an inference policy and metrics. The compact [MLP](docs/learner.md), [ResNet](docs/deep-policy.md) and [eight-token Transformer](docs/transformer-learner.md) benchmarks use their own policy interfaces. The Transformer path is opt-in with `actor.fuse_transformer()` before CUDA Graph capture. Only load trusted checkpoints. Use a separate environment for other packages that install the `mahjong` namespace.

## Performance at 8,192 tables

![PPO learner speedups of 1.17×, 1.70× and 1.66×, and end-to-end speedups of 3.26×, 2.00× and 2.17×, for MLP, ResNet and Transformer.](docs/figures/ppo-comparison.svg)

Each pair ran on one RTX PRO 6000 Blackwell against [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) with a native JAX/Optax learner. The left panel times learning on identical rollout buffers. The right panel includes online self-play and one PPO update. Dots show median paired ratios and whiskers span the observed range.

| Policy | Hands won | RiichiForge decisions/s | Native JAX decisions/s | End-to-end ratio |
|---|---:|---:|---:|---:|
| MLP | 86.13% | 2,436,273 | 748,226 | 3.26× |
| ResNet | 84.46% | 719,535 | 360,350 | 2.00× |
| Transformer | 84.04% | 760,973 | 350,980 | 2.17× |

The initial policies were fitted on 80,000 Tenhou games. Online PPO used new simulated games. [Data sources and scope](docs/data-usage.md)

Each rate is the median of five timed updates from the same initial policy. A win means a hand ended by ron or tsumo. One ResNet table took different actions at a near tie, with identical final points. The results cover these models and this GPU. They do not establish playing strength or long-run training equivalence.

[v0.6.0 bilingual report](docs/figures/riichiforge-v0.6.0.pdf) · [Methods and limits](docs/performance.md) · [Raw timings](bench/results) · [XeLaTeX sources](bench/figures)

## Rule checks and reproduction

We replayed **100,000 Tenhou hanchans** across RiichiForge CPU, CUDA and MahJax. Direct replay passed 99,873 games. The remaining 127 required documented inferences for omitted events. After two rule fixes, all three implementations agreed on the acting seat, action and 87 legal bits at **65,867,380 prompts**. The corpus was used for debugging. [Read the regression protocol](docs/tenhou.md).

Check the published figures and replay counts on CPU using the Python standard library.

```bash
python3 bench/figures/build.py --check
python3 bench/tenhou/audit.py
```

These checks use aggregates. Game logs, player indices, weights and private rollout buffers are excluded. See [benchmark setup](docs/performance.md) for full runs and [contributing](CONTRIBUTING.md) for native builds, tests and performance reports.

## License

RiichiForge's original software and documentation are available under the [MIT License](LICENSE). Preserve the copyright and permission notice when sharing copies or substantial portions. See [NOTICE](NOTICE) for pybind11. The license grants no rights to external game records or third-party models. [Citation](CITATION.cff)
