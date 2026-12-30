# Continuous PPO with two independent optimizers

[Report / 中文实验报告](../../docs/continuous-ppo.md) · [Per-update summaries](../results/continuous-2026-12-15) · [Offline checks](audit_continuous.py)

## Run

Use the [selective-call setup](../open_bc/README.md) and the pinned MahJax 0.3.4 checkout. Each comparison runs on a single GPU. This experiment needs only the synthetic teacher metadata and the two fitted policies. It never reads human games. For tests starting without weights, first follow the generation and fitting steps in the open-call study.

```bash
bash bench/continuous/reproduce.sh artifacts/open artifacts/continuous
```

The script copies only `teacher.json` and the two `bc.json` files into the run's
`inputs/` directory for offline verification. Each run must match its own raw
teacher hash and fitted policies. Across regenerations the audit ignores the
Slurm job ID and per-fold elapsed time while comparing all other teacher fields,
including observation and label hashes. The published records remain pinned to
the archived input and policy hashes. The full audit targets the recorded PRO
6000 software stack and scale 1.0. Use the individual run command below for
other configurations.

For one matched run, use a fresh results and checkpoint directory. The first full update warms the two pipelines and changes both policies. The following ten updates are timed.

```bash
bash bench/continuous/run.sh train_loop transformer 8192 \
    --root artifacts/open --rounds 10 --lr 3e-5 \
    --out artifacts/trial-low --checkpoints artifacts/saved-low
```

The four-player half-game environment, 124 policy inputs, 87 actions and network definitions are the same as in the [packed-policy study](../fast_infer/README.md). Each iteration uses new tables and independent decisions. Only the initial policies and the per-iteration deal and sampling seeds are shared. Each arm consumes its own rollout and retains its parameters, Adam moments and step counter. The two inputs to the learners can diverge after the first update. The separate [fixed-buffer control](control.py) copies the same nonzero Adam state into each test arm for timing one learner update.

## Restore

A checkpoint directory holds paired NumPy archives. In each file `p/<name>`, `m/<name>` and `v/<name>` are named FP32 arrays, and `step` is the cumulative Adam minibatch counter. Retained indices include zero, the midpoint and the final iteration. Use the matching JSON as the record. The initialization weights must be the original ones, especially for the optional KL reference.

```bash
bash bench/continuous/run.sh train_loop transformer 8192 \
    --root artifacts/open --lr 3e-5 --rounds 10 \
    --resume artifacts/saved-low/transformer-8192-93011 \
    --record artifacts/trial-low/transformer-8192-93011.json \
    --out artifacts/next-low --checkpoints artifacts/next-saved
```

The command validates shapes, dtypes, digest and optimizer count, then advances from the next seed. Use `--index` for the retained midpoint. Supply `--anchor-coef 0.2` when continuing the 512-table KL sensitivity experiment. Keep the model and optimizer files out of public Git. The aggregate records are sufficient for the offline audit.

## Measurement

- Rates divide total active decisions by total synchronized wall time. End-to-end timing charges both arms the cost of fresh deal initialization and random sampling inputs. It includes any CUDA policy refresh, wall staging, observation generation, policy calls, action sampling, game transitions, permutations and learning. The timed window excludes JIT compilation, graph capture, validation probes and checkpoint I/O.
- The JAX implementation uses a precompiled, bounded rollout and a fixed permutation capacity. Empty minibatches never advance the optimizer. The last real minibatch uses its actual size. Both arms stop collection on 32-tick boundaries, enforce the same capacity limits and reject incomplete tables. CUDA uses compact rows. Its GAE kernel walks each table backwards, keeping separate state for its four seats.
- Statistics use a deterministic sample of 32,768 active decisions per update. The KL estimate uses the mean of `exp(log_ratio) - 1 - log_ratio` between the updated and rollout policies. Clip fraction uses sampled probability ratios outside [0.8, 1.2]. These probes describe policy movement, not playing strength. The optional anchor loss uses the full legal-action distribution of the fixed synthetic initialization in every minibatch on both devices.
- The release records include a rejected Transformer tuning trial with transposed tail products. Reproduction runs the accepted implementation. The audit checks the rejected control if its historical record is present.

```bash
python3 bench/continuous/audit_continuous.py --out summary.json --csv steps.csv
python3 bench/continuous/plot_continuous.py --pdf-dir artifacts/figures
```
