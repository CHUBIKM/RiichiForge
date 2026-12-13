# Original RiichiForge vs MahJax benchmark

[Current v0.6.0 results](performance.md) · [Release report](figures/riichiforge-v0.6.0.pdf)

[Overview](../README.md) · [中文](../README.zh-CN.md) · [Bilingual PDF](figures/riichiforge-benchmarks.pdf) · [Measurements](../bench/results/2026-12-12) · [Scripts](../bench/rules)

**RiichiForge delivered 2.63× to 2.85× the end-to-end PPO throughput of MahJax across four batch sizes** on a single RTX PRO 6000 Blackwell. At 4,096 tables, four updates with a shared PyTorch learner took 25.03 s with MahJax and 9.12 s with RiichiForge. Rollout accounted for almost all of the difference.

![The same four PPO updates took 25.03 seconds for MahJax and 9.12 seconds for RiichiForge.](figures/mahjax-time.svg)

The [additional workload study](workloads.md) adds native JAX and CPU hybrid baselines, high-win replays and a full-step latency breakdown. Its single-update protocol differs from this continuous training experiment.

## Check recorded results on any CPU

From the repository root, use Python 3.10+ with assertions enabled. Only the standard library is needed.

```bash
python3 bench/rules/audit.py bench/results/2026-12-12 --verify 1025 --pair 1024 --pair 1029 --pair 1028 --pair 1030 --train 1026 --out summary.json
python3 bench/rules/charts.py --check
```

The first line starts with `23296 268796 23250981` for hanchans, hands and decisions. The audit compares counts and hashes, then recomputes rates from raw timings. Replaying the trajectories themselves requires the reference generator below.

The figure check regenerates numeric inputs in a temporary directory and verifies SHA-256 digests of the source code, measurements, plot tables, SVGs and PDF against [the saved manifest](figures/figure-hashes.json). No TeX installation is required for this check.

## Typeset the figures and tables

[Figures](../bench/rules/latex/figures.tex) use PGFPlots and TikZ. The [four-page report](../bench/rules/latex/report.tex) uses `booktabs` and includes these exact plots. Pages 1–2 are Chinese and pages 3–4 are English. Install XeLaTeX with PGFPlots 1.18, standalone, xeCJK, Fandol, TeX Gyre and Latin Modern, plus Poppler's `pdftocairo`. The published build used TeX Live 2026.

```bash
python3 bench/rules/charts.py --bundle dist/RiichiForge-LaTeX.zip
python3 bench/rules/charts.py --check
```

The [build script](../bench/rules/charts.py) verifies the results, generates numeric inputs, compiles both PDFs and converts the eight chart pages to SVG with glyph outlines. The ZIP includes the generated data, LaTeX files and both PDFs. To typeset it independently, extract it and run `xelatex figures.tex` followed by `xelatex report.tex` in its RiichiForge directory. TeX and Poppler releases can produce different binary encodings.

Figure 1 pairs the two measured rates on a logarithmic axis. Separation encodes their ratio. Figure 2 uses logarithmic axes for both table count and throughput. Figure 3 uses a logarithmic table count and a linear throughput axis starting at zero. Only marked points are measurements. The connecting lines guide the eye. Figure 4 stacks the two time components on a linear scale in seconds.

The CPU series is a reference. All reported environment ratios divide RiichiForge CUDA throughput by MahJax throughput, using unrounded data.

## Environment

One NVIDIA RTX PRO 6000 Blackwell Server Edition, CUDA 12.8, JAX 0.7.2 and [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f). The CPU baseline used 16 OpenMP threads on an AMD EPYC 9335. The upstream environment uses `red_4p`, `half`, `auto` and default placement points.

![At 512, 4,096 and 16,384 tables, GPU environment speedups were 6.21×, 12.35× and 29.26×.](figures/mahjax-environment.svg)

| Tables | MahJax decisions/s | RiichiForge CPU | RiichiForge CUDA | CUDA / MahJax |
|---:|---:|---:|---:|---:|
| 512 | 274,136 | 7,499,869 | 1,702,694 | 6.21× |
| 4,096 | 1,074,397 | 7,307,001 | 13,265,821 | 12.35× |
| 16,384 | 1,585,236 | 7,244,516 | 46,387,937 | 29.26× |

The mixed policy includes uniform, win-first and call-heavy tables. Both implementations choose actions independently using the same seed, table and decision index. Timing counts all active prompts, including forced choices and passes. We exclude initialization, compilation, diagnostics and padding. The median uses five GPU trials or three CPU trials after warm-up.

MahJax runs a JIT-compiled batched loop until the last table ends. CUDA runs one continuous loop per table. MahJax computes possible new deals on each step. Native backends shuffle on a hand transition, then load the corresponding reference wall. The ratios include these scheduling and dealing differences. At 512 tables the 16-thread CPU backend led both GPU paths. At 4,096 and 16,384 tables RiichiForge CUDA led the comparison.

### What was checked

Five datasets cover 23,296 complete hanchans. Two use the upstream rule-based player and supply its chosen actions for replay. The others use the mixed policy. Before each action the checker compares all 87 legal bits, the acting seat, that player's red-aware hand, dealer, round, counters, live tiles, four scores, riichi flags and dora indicators. It checks termination, scores and ranks at the end.

Both native paths matched all 23,250,981 checked prompts. The test includes 6,905 tsumo and 15,966 ron hands. Triple ron did not occur in these traces. [Constructed cases](../tests/test_mahjax.cpp) cover that rule and liability payments. These datasets helped debug the implementation. They do not exhaust every state, private observation or yaku and fu combination.

## Same learner, two environments

[Paired PPO](../bench/rules/ppo.py) uses the same FP32 PyTorch MLP with 120,408 parameters, red-aware hand counts, a legal mask and 87 action logits. Both paths share sampling uniforms, per-seat GAE, two PPO epochs, minibatches of 8,192 and Adam. The MahJax path includes DLPack interchange with PyTorch. The ratios apply to this integration. A pure JAX learner would be a separate comparison.

![End-to-end PPO throughput by batch size with the same PyTorch network.](figures/mahjax-ppo.svg)

### Throughput by batch size

Rates divide total active decisions by total elapsed seconds across four measured updates. Both environments sampled exactly the same number of decisions in each pair.

| Tables | Decisions | MahJax rollout | RiichiForge rollout | MahJax PPO | RiichiForge PPO | PPO ratio |
|---:|---:|---:|---:|---:|---:|---:|
| [1,024](../bench/results/2026-12-12/pair-1024.json) | 4,275,108 | 358,855 | 1,123,496 | 327,796 | 866,216 | **2.64×** |
| [2,048](../bench/results/2026-12-12/pair-1029.json) | 8,508,961 | 578,883 | 2,023,276 | 502,510 | 1,320,610 | **2.63×** |
| [4,096](../bench/results/2026-12-12/pair-1028.json) | 16,985,788 | 823,925 | 3,620,534 | 678,648 | 1,863,108 | **2.75×** |
| [8,192](../bench/results/2026-12-12/pair-1030.json) | 33,937,792 | 1,120,832 | 6,730,904 | 869,217 | 2,473,158 | **2.85×** |

Each batch size used seed 8028 with alternating backend order. The first update warmed up both paths. All 20 paired updates matched across trajectory, table index, final point and post-update weight hashes. Timings exclude initial deals, preparation of paired walls and hashing. Each batch size was tested in one run. The four updates in that run share optimizer state. Whiskers show the lowest and highest observed single-update rates. They do not estimate confidence intervals.

At 4,096 tables, rollout took 20.62 s with MahJax and 4.69 s with RiichiForge. Learning took 4.41 s and 4.43 s respectively. This reduced end-to-end time by **63.6%**. The environment-only and PPO runs use different policies and timing boundaries.

### Separate native training benchmark

The [native training run](../bench/results/2026-12-12/train-1026.json) used 64 channels, 16 residual blocks, 4,096 tables and a 7,168-sample minibatch. It automatically accepts wins and sole actions. After warm-up, 12,658,650 non-forced decisions took 7.38 s in collection and 23.36 s in learning. That is **411,812 decisions/s** with 7.93 GiB peak PyTorch allocation.

## Run on a GPU

The tested stack used Linux, Python 3.12, PyTorch 2.8.0+cu128, Triton 3.4.0, NVRTC 12.8 and driver 580.178.04. Use a fresh `.venv` at the root. The installation below assumes a matching NVIDIA driver and Linux x86-64. GPU jobs require `libcuda.so.1` and `libnvrtc.so.12` at runtime.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install '.[rl,test]'
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
python -m pytest -q tests/python/test_device_arena.py
```

For the upstream comparison use a second environment for JAX. The benchmark scripts expect Bash, GNU tools, g++ with OpenMP and the two environments at the paths shown. The [pin script](../bench/gpu/pin_mahjax.sh) fetches the upstream archive when no local copy is supplied.

```bash
bash bench/gpu/pin_mahjax.sh
python3.12 -m venv xgpu/jax
xgpu/jax/bin/python -m pip install -r bench/gpu/jax-requirements.txt
bash bench/cuda/build_native.sh
bash bench/rules/run.sh reference --n 512 --seed 75039
bash bench/rules/run.sh expert --n 256 --seed 89312
bash bench/rules/run.sh verify xgpu/output/ref-manual.npz xgpu/output/rule-manual.npz
for tables in 1024 2048 4096 8192; do
    bash bench/rules/run.sh ppo --batch "$tables" --updates 5 --seed 8028
    mv "xgpu/output/pair-${SLURM_JOB_ID:-manual}.json" "xgpu/output/paired-${tables}.json"
done
bash bench/rules/run.sh train --matches 4096 --minibatch 7168 --updates 4 --seed 68301
```

These commands assume a direct shell. Under Slurm replace `manual` with the generating job ID. Verification uses one CPU thread outside Slurm unless `SLURM_CPUS_PER_TASK` is set. Each direct run of the same mode reuses its output name. Save the files before repeating. For the remaining datasets use reference pairs (tables, seed) of (4096, 1235) and (16384, 90275), and expert pair (2048, 65556). The full trajectories require more memory than the summary audit.
