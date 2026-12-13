# CUDA ablation protocol

These controls run against a source checkout. None changes a public training default. Use the [Linux CUDA setup](../../docs/benchmarks.md#run-on-a-gpu) with the same GPU, PyTorch and Triton versions for every arm. The measurements used one assigned RTX PRO 6000 Blackwell per process, Torch 2.8.0+cu128, Triton 3.4.0 and NVRTC 12.8. Keep the native extensions and the Python sources in sync.

## Offline verification

```bash
python3 -B bench/ablation/audit.py --out /tmp/ablation-summary.json
```

The audit reads the [published measurements](../results/ablation-2026-12-13) and the [reference replay summaries](../results/workloads-2026-12-12). Run with assertions enabled. It checks complete trial blocks, hashes, reference outcomes, update budgets, finite timing samples and the pairing of each control. `python3 bench/ablation/plot.py` regenerates the two SVGs with XeLaTeX and Poppler.

## Reproduction on a GPU

Run from the project root. In a fresh environment, install the training dependencies and build the native extensions first. For the rule study use the fixed `rule-512`, `rule-4096` and `mixed-4096` decks and reference prompts from the [replay workload](../rules/study.sh). If needed run `bash bench/rules/study.sh replay xgpu/inputs` in the paired MahJax setup. It needs the separate JAX environment. The other ablations require no MahJax installation or downloaded weights.

```bash
# Optional CPU-only compilation, specialized for SM120
bash bench/ablation/compile.sh

# Run in separate processes. Choose a new directory for each study.
dest=xgpu/ablation
bash bench/ablation/run.sh rules "$dest" xgpu/inputs
bash bench/ablation/run.sh ppo4096 "$dest"
bash bench/ablation/run.sh ppo512 "$dest"
bash bench/ablation/run.sh kernels "$dest"
bash bench/ablation/run.sh rounding "$dest"
bash bench/ablation/run.sh phases "$dest"
bash bench/ablation/run.sh residual "$dest"
python3 bench/ablation/audit.py "$dest"
```

The reference identity check compares compressed NPZ bytes with the pinned SHA-256 values. Regenerated compressed archives can differ between environments. Preserve the original hashes and report that as a different dataset if the bytes differ. Scripts overwrite their output files in the selected directory.

## Controls and timing boundaries

For a given seed, define the time change as `100 * (time_control / time_full - 1)`. Positive means disabling the optimization took longer. Report the median of paired changes and the observed extrema. Different controls share a baseline and can interact. Do not sum the columns or interpret the extrema as confidence intervals.

- [Rules](rules.py) compiles a temporary overlay. The full version uses the same specialized hand functions as production. One control replaces the direct win test with a full shanten calculation. Another tries every physically possible winning tile under the profile's wait convention. Both still use the suit tables. Cadence arms invoke the same kernel with different stop indices. Inputs and initial resets are outside timing. The timer includes dispatch and the final GPU fence. Every configuration replays the same stored actions. The trace checker and terminal checks run outside timing. Six blocks rotate the order of six configurations.
- [Full PPO](ppo.py) uses the 64-channel, 16-block actor, four-player red-fives half games, chunk 64, cap 2,048 and two epochs. One priming update at seed 92013 warms each variant. Before each measurement the reference's post-warm-up weights, Adam moments and counters are copied back in place. The deal and GPU shuffle stream use one of five seeds, 97100–97104. These are paired one-update trials starting at a common checkpoint, not five training runs to convergence. The rollout includes activation of new games, packing and GAE. The learner includes behavior-probability verification, gradients, clipping, guarded Adam and final reporting. Count only non-forced policy decisions. Timing excludes construction, warm-up, restoration and validation hashes. Stages are fenced. The temporary memory field excludes resident graph pools.
- [Graph and fusion controls](controls.py) operate only in the benchmark process. Uncaptured rollout retains the same record copies. Uncaptured learning removes the verification, gradient and Adam graphs together and copies each metric result into stable storage. No-cache removes creation and gathering of the one-byte-per-tile cache and reconstructs features on each learner visit. Split ReLU materializes the FP16 result before an in-place ReLU. Split backward separates the input gradient from the preceding activation and bias reduction. Split score separates tanh from the dot product while keeping the same backward. The persistent small-batch inference path is eligible only at the smaller table count for rollout. A stock-module repeat measures sensitivity to the benchmark wrapper and elapsed-time variation.
- [Kernel timings](kernels.py) use tensors intercepted from the first real learner minibatch of a 512-table rollout. Batch sizes 1,024 and 7,168 refer to learner rows. The control for the middle residual layer uses the same 34-position halo. Timers use CUDA events around 80 graph replays, with nine blocks. This is hot-input timing. The cuDNN control uses channels-last FP16 convolution and a separate skip/activation. Split-K and cuDNN comparisons with differing outputs are numerical diagnostics. Counts from the optional profiler are separate from timings.
- [Phase timings](learner.py) sample 48 full minibatches from the next real rollout after warm-up. Timers delimit gather, the captured forward/loss/backward/clip workload and the optimizer. This probe omits verification sweeps and gate bookkeeping. All later updates are discarded. Device kernel times from profiling can overlap and must not be added to host timings.
- The rounding diagnostic retains an unfused FP32 pre-bias buffer, then executes bias, residual and activation in a separate kernel. It gets its own report even if the post-update state differs. Never use such a result as evidence of bitwise-equivalent training. The [layer probe](diagnose.py) checks both alternatives on each of 33 layers in the first 16 minibatches, advancing only the reference weights. The follow-up pair keeps the input projection intact and moves the bias, residual where present, and ReLU for the remaining 32 convolutions to a second kernel with an FP32 intermediate.
