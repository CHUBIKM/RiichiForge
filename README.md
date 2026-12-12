# RiichiForge

**A C++20 riichi mahjong engine for CPU simulation and GPU self-play.** Run one hanchan from Python, or keep thousands of four-player tables, policy inference and PPO updates on an NVIDIA GPU. The CPU and CUDA paths share the rule and scoring sources.

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Benchmarks and reproduction](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

On a single RTX PRO 6000 Blackwell at 4,096 tables, RiichiForge delivered **2.75× the end-to-end PPO throughput** of [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) with the same PyTorch learner. Trajectories and updated weights matched in all five rounds.

![At 4,096 tables RiichiForge achieved 12.35× MahJax environment throughput, 4.39× rollout throughput and 2.75× end-to-end PPO throughput.](docs/figures/mahjax-throughput.svg)

The environment benchmark uses a mixed legal policy. Rollout and PPO use the same FP32 network on both engines. [Bilingual report (PDF)](docs/figures/riichiforge-benchmarks.pdf) · [LaTeX sources](bench/rules/latex) · [Timings and methods](docs/benchmarks.md)

## Run your first match

Start in the directory containing `pyproject.toml` and `examples/first_match.py`. Use Python 3.10+, a C++20 compiler and CMake 3.20+. The commands below use a Unix shell. Install from this source tree in a fresh environment. The first example needs only the native extension and NumPy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/first_match.py --seed 42
```

```text
hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]
```

The [example](examples/first_match.py) takes available wins and otherwise samples legal moves. It collects all responses to a discard before resolving any claim. The output lists final points and one-based ranks in seat order.

## Choose a ruleset

| Profile | CPU | CUDA | Interface |
|---|---|---|---|
| `mahjong_soul` (default) | Four or three players | Four players | Native turn and reaction candidates |
| `mahjax_red_4p` | Four players | Four players | Red fives, half game, automatic round transitions. CUDA also exposes MahJax action IDs |

```python
import riichiforge as mj

match = mj.MatchEngine(seed=42, rules="mahjax_red_4p")
game = match.game
print(game.current_player, len(game.legal_turn_actions()))
```

For three players use `mj.MatchEngine(seed=42, three_player=True)`. For all individual MahJax prompts use `CudaArena(..., rules="mahjax_red_4p")` with `reset(policy=False)`. The [API guide](docs/architecture.md) explains the difference between a candidate index and a global action ID.

The distribution and rules API are named `riichiforge`. Training commands retain the `mahjong.rl` namespace. Use separate environments for other packages that provide `mahjong`.

## Train a policy

Install PyTorch and the test dependencies in the same environment. A small CPU run exercises one complete PPO update.

```bash
python -m pip install '.[rl,test]'
python -m mahjong.rl.train_ppo --device cpu --updates 1 --matches-per-update 2 --output artifacts/cpu-demo
```

For GPU training use Linux with a compatible NVIDIA driver, CUDA-enabled PyTorch, Triton and NVRTC. See the [tested environment and setup](docs/benchmarks.md). JAX is only needed to run the upstream comparison.

```bash
python -m mahjong.rl.train_device --rules mahjax_red_4p --matches 256 --minibatch 1024 --updates 1 --output artifacts/gpu-demo
python -m mahjong.rl.train_device --resume artifacts/gpu-demo/latest.pt --updates 1 --output artifacts/gpu-demo
```

Use a fresh output directory for a new run. Resume restores the saved rules and optimizer. The device trainer also writes `public_policy.pt` for inference and `metrics.jsonl` for analysis. Only load checkpoints you trust.

## What runs on the GPU?

```mermaid
flowchart LR
    Rules["C++20 rules and scoring"] --> CPU["Native CPU tables"]
    Rules -->|NVRTC| GPU["CUDA tables"]
    GPU --> Frames["Seat observations and legal moves"]
    Frames --> Policy["Batched policy"]
    Policy -->|Actions| GPU
    Policy --> Rollout["Complete hanchans"]
    Rollout --> GAE["Per-seat GAE"]
    GAE --> PPO["PPO and Adam"]
    PPO -->|Updated weights| Policy
```

## RiichiForge vs MahJax

Both engines play complete four-player red-fives hanchans on identical walls. These 4,096-table results count active decisions, including passes and forced moves. Each ratio uses the unrounded measurements in its own row.

| Workload | MahJax 0.3.4 | RiichiForge CUDA | Speedup |
|---|---:|---:|---:|
| Environment with a mixed legal policy | 1.07 M/s | 13.27 M/s | **12.35×** |
| Rollout with a shared PyTorch MLP | 0.82 M/s | 3.62 M/s | **4.39×** |
| Rollout through PPO and Adam with that MLP | 0.68 M/s | 1.86 M/s | **2.75×** |

Each point divides the total decision count by elapsed time across four updates after warm-up. Whiskers show the observed range of individual update rates. Across four batch sizes, end-to-end speedups ranged from **2.63× to 2.85×**. At 8,192 tables, RiichiForge reached **2.47 million decisions/s** and MahJax reached **0.87 million/s**. [Raw five-update run](bench/results/2026-12-12/pair-1030.json).

![At 1,024, 2,048, 4,096 and 8,192 tables the paired PPO speedups were 2.64×, 2.63×, 2.75× and 2.85×.](docs/figures/mahjax-ppo.svg)

**Where the time went.** At 4,096 tables, collecting 16,985,788 decisions took 20.62 s with MahJax and 4.69 s with RiichiForge. Learning took about 4.4 s in both runs. Together the four measured updates went from **25.03 s to 9.12 s**. The MahJax path includes JAX–PyTorch interchange via DLPack. Playing strength was outside this comparison.

[Environment scaling](docs/figures/mahjax-environment.svg) · [PPO time breakdown](docs/figures/mahjax-time.svg) · [Full tables and methodology](docs/benchmarks.md)

The project's larger 64-channel, 16-block policy reached **411,812 non-forced decisions/s** through PPO in a separate run. Its network and counting convention differ from the paired benchmark.

Across 23,296 reference hanchans, CPU and CUDA each matched all **23,250,981** checked decisions, final points and ranks. The suite covers all 86 actions used by automatic round transitions. Rare scoring combinations and individual yaku still need further tests. [Inspect the data](bench/results/2026-12-12) or [recompute the comparisons](docs/benchmarks.md) without a GPU.

## Build and test

The native engine also builds without Python.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

After installing the Python extras above, run `python -m pytest -q`. Hardware-specific tests skip when their prerequisites are missing.

[Native rules](include/riichi) · [Bindings](bindings) · [CUDA environment](python/mahjong/rl/device) · [PPO](python/mahjong/rl/device_ppo.py) · [Differential tests](bench/rules) · [Third-party software](THIRD_PARTY.md)
