# Synthetic self-play with selective calls

[Results and methods / 实验报告](../../docs/open-ppo.md) · [Aggregate measurements](../results/open-bc-2026-12-14) · [Prior synthetic study](../heuristic/README.md)

## What changed

The [earlier teacher](../heuristic/efficiency.cpp) passed on all calls. The [open-hand teacher](teacher.cpp) examines the actual claimable tile, the player's tiles and exposed melds, the seat and round winds, and the legal actions. It uses no other players' private tiles, future wall tiles, game records, pretrained weights or hidden-information search.

- Take a win, then prefer riichi when legal. For calls, project each legal chi, pon or open kan. The target hand must have an exposed value meld or a viable all-simples route.
- After chi or pon, evaluate legal discards with the immediate discard restrictions. Reject zero improving tiles. Prefer lower shanten and more improving copies. A value pon can keep the same shanten when the starting shanten is at least two. The copy count discounts tiles in the player's hand and melds.
- Consider open kan only if shanten does not worsen and either a value meld is secured or an already open hand can stay all simples. Do not simulate a future replacement draw. Other optional kans are outside this teacher's strategy.
- For an open all-simples route without a secured value meld, prioritize discarding an outside tile. Continue evaluating shanten, improving copies, edge and red-tile tie breaks.

The benchmark students keep the previous 124 inputs, including 37 tile counts and 87 legal-action bits. These inputs omit some context used by the teacher, including the identity of the offered tile as a separate input and the seat and round winds. Policies learn from masked action labels. No override, action quota or tie-breaking rule from the teacher is used during timed play. The observed behavior is a synthetic systems workload. No human population is used to calibrate it.

## Run the full study

Use the [GPU setup](../../docs/benchmarks.md) with a C++20 compiler, OpenMP, project Python environment, JAX environment and [pinned MahJax source](../gpu/pin_mahjax.sh). From the repository root inside an allocation, with a new output directory, run

```bash
bash bench/open_bc/reproduce.sh artifacts/new-open-study
```

The script regenerates six independent folds of 4,096 games, then [checks every label and byte digest](verify.py). Five folds are available for training and one for evaluation. The evaluation fold supplies 256 disjoint batches per inference size, sampled without replacement within each size. The policy, optimizer, game and timing implementations are shared with the earlier experiment. Some modules under `bench/tenhou` supply model definitions, hashing and device configuration. The log extraction and replay paths are never invoked.

The [holdout diagnostic](holdout.py) uses the deployed parameters on CPU. It distinguishes decision points with a legal chi, pon or open kan from the much larger set of discard prompts. The Brier score measures the error of the predicted probability of calling against the teacher's binary choice. The constant comparator always predicts the empirical frequency on these same held-out prompts. This diagnostic is outside all GPU timings.

The [untimed replay](actions.py) checks the same initial weights, discrete trace and payoffs as each CUDA trial. Before every action it records the public hand ordinal. A seat is open if it chose one or more chi, pon or open kan actions in that hand. The denominator is four times the number of completed hands. A closed kan never counts as an open call. Action uptake divides the number of calls by the number of prompts where at least one call was legal. Multiple legal choices on one prompt count as one opportunity.

## Recompute without GPU or demonstration arrays

```bash
python3 bench/open_bc/audit_open.py --out summary.json --csv rates.csv
python3 bench/open_bc/plot_open.py --pdf-dir artifacts/figures
python3 bench/open_bc/report.py --out artifacts/figures
```

Rendering the bilingual vector plot and the two-page Chinese report requires XeLaTeX and Poppler. The [paired benchmark](../deep/train.py) uses one warm-up and five timed repeats. For each pair, the learner-only control uses identical GPU buffers. The online endpoints independently sample actions, count actual decisions and include both collection and optimization. See the report for pairing mismatches and numerical errors.
