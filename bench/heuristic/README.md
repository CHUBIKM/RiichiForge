# PPO with synthetic demonstrations

These experiments need no human games, dataset access, pretrained models or replay files. Both teachers play all four seats in fresh four-player red-five hanchans. The inference, learner and rollout comparisons use the same policy definition and the same paired timing code for each teacher. The model inputs are 37 tile counts and 87 legal-action bits.

[Performance report / 中文实验报告](../../docs/heuristic-ppo.md) · [Measurements](../results/heuristic-2026-12-14)

## Reproduce

Use a Linux GPU allocation with the [paired benchmark environment](../../docs/benchmarks.md), including the compiled native extension, the two Python environments and the [pinned MahJax checkout](../gpu/pin_mahjax.sh). The C++ teacher needs a C++20 compiler and OpenMP. The tested GPU was an RTX PRO 6000 Blackwell Server Edition with driver 580.178.04. The Python stack used PyTorch 2.8.0+cu128, JAX 0.7.2, Optax 0.2.6 and MahJax 0.3.4.

```bash
bash bench/heuristic/reproduce.sh artifacts/new-synthetic-run
```

The script requires a new path. Reserve at least 5 GiB for both synthetic training sets and the temporary arrays. It builds demonstration arrays and student weights locally. Keep these files separate from the aggregate timing records. The modules under `bench/tenhou` supply existing network, array digest and device configuration functions. No log loader or dataset preparation code runs in this experiment.

## How to read the experiment

The high-win-rate students made no open calls in the 8,192-table comparison, even though the rules allowed them. Use the MahJax teacher control to examine a workload with calls. Neither workload establishes human-like play.

- The [primary teacher](efficiency.cpp) stays closed, declares riichi when possible and takes wins. It minimizes shanten and then maximizes ukeire using only hand counts, with deterministic edge, red-tile and action-ID tie breaks. Its wall seeds are 570010–570015. [The control](generate.py) calls MahJax's own rule-based player with seeds 458110–458115. Each teacher generates six disjoint batches of 4,096 complete games. Five batches are used for fitting. The last batch is reserved for inference.
- [Fitting](fit.py) starts from fresh random parameters and a zero value head. Only states with multiple legal choices enter the masked cross-entropy objective. The control uses 8/5/5 epochs and the primary experiment uses 16/10/6 for MLP/ResNet/Transformer. The comparison between teachers also changes the fitting budget. It cannot isolate a teacher-only effect.
- Five logit multipliers (1, 1.5, 2, 3, 4) are evaluated on the same independent 512-game pilot. The closest win fraction to 84% fixes the multiplier before any timed game. The [performance path](compare.py) never forces wins, calls, riichi or discards. Inference samples held-out decisions without replacement. Multiple decisions can belong to one game. [Five additional groups](confirm.py) of 2,048 games test the locked policies on new walls without collecting timings.
- For each batch, run one warm-up and five measured pairs in alternating backend order. Inference issues 256 forward calls per repeat on the same FP32 inputs. Both arms preserve the 87 logits and the value. CUDA Graph input copies and output clones are included. [Paired PPO](../deep/train.py) starts each arm from the same policy, walls and Gumbel variates, with fresh Adam state. Setup, JIT, graph capture, permutation generation, offline validation and behavior cloning are excluded.
- The isolated learner uses the same CUDA rollout bytes in both implementations. End-to-end times add each backend's own rollout and update within that repeat. Use each backend's own decision count for the end-to-end denominator. Both learners perform seat-wise GAE, probability verification and two PPO epochs with 8,192-row minibatches and gradient clipping. Rates count active decisions once, including forced prompts and excluding terminal padding.
- [Input checks](verify_inputs.py) verify all labels, hashes and sampled inference batches and regenerate the primary demonstrations. [Action checks](composition.py) replay the 8,192-table CUDA pilot from the initial weights and seed and verify its full discrete trace and final scores before reporting action frequencies.

## Offline verification

Only the aggregate JSON files and standard Python library are needed to recompute the published comparisons. Rebuilding the plot also requires XeLaTeX and Poppler.

```bash
python3 bench/heuristic/audit.py --out summary.json --csv rates.csv
python3 bench/heuristic/plot.py --pdf-dir artifacts/figures
```

Each ratio is the median of five within-pair ratios. The range describes timing variability on one seed. Use the separate confirmation runs to assess the frequency of winning hands on other seeds.
