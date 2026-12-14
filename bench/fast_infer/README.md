# Packed FP32 policy inference

[Study / 实验报告](../../docs/fast-inference.md) · [Timings](../results/fast-infer-2026-12-14) · [Input workload](../open_bc/README.md)

## Use a frozen rollout policy

[PackedPolicy](../../python/mahjong/rl/models/fast_inference.py) accepts the 124–256–256–88 ReLU MLP or an eight-token `TilePolicy("resnet")`. It snapshots the parameters on the current GPU and returns 87 logits and one value per row. Inputs must be contiguous FP32 CUDA tensors shaped `[batch, 124]`, with 1 to 65,536 rows. The controls below assume a single device and stream with FP32 matmul, TF32 disabled and no autocast. The tested stack is PyTorch 2.8.0+cu128 and CUDA 12.8 on Blackwell. The implementation uses the PyTorch internal `_addmm_activation` operator. Other PyTorch versions may need a compatibility check.

```python
import torch
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.models.fast_inference import PackedPolicy

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = TilePolicy("resnet").cuda().eval()
policy = PackedPolicy(model)
obs = torch.zeros((512, 124), device="cuda", dtype=torch.float32)
predict = policy.capture(512)
scores = predict(obs)
# After updating model, before the next rollout
policy.refresh_(model)
updated_scores = predict(obs)
```

For fixed-size batches `capture(n)` uses the same graph replay as the [benchmark](../deep/bridge.py) with an additional Python input check. It copies the input and clones the result on every replay so all outputs stay valid. A snapshot is independent of optimizer updates. Call `refresh_` outside capture between rollouts, on the same stream as graph replay. It copies updated weights into the same buffers, keeping graph pointers stable. Serialize refresh and inference. Keep the original model for gradients and checkpointing.

## Reproduce the GPU comparison

Use the [open-call study](../open_bc/README.md) environment. If you have not generated the synthetic folds and corresponding weights, first run the initial study in an unused directory. The second command reuses that directory and requires a different, new output path. It trains no new behavior-cloning policy.

```bash
bash bench/open_bc/reproduce.sh artifacts/open
bash bench/fast_infer/reproduce.sh artifacts/open artifacts/packed
bash bench/fast_infer/run.sh sanitize
```

The last command runs the CUDA boundary checks under Compute Sanitizer. Set `SANITIZER` to its executable path if needed. The same-device ablation rotates the original, intermediate and final CUDA paths through five timed rounds. It checks all held-out output columns and uses the same input digest as the JAX comparison. For MLP the intermediate path fuses bias and ReLU. For ResNet it packs the convolution weights and uses three-token windows, leaving the residual update separate.

Primary timings use a fresh process per architecture and batch size. The JAX comparison and CUDA-only ablation are separate runs. The optimized actor collects the rollout. Both learners use their original training implementations. Each online trial starts with the same initial policy and an empty optimizer. Packing is a per-policy setup cost outside those timings. The [refresh test](refresh.py) uses three Adam updates and graph replays to check buffer lifetime separately.

The refresh diagnostic runs in two processes with deterministic cuDNN convolution backward enabled. The offline checks compare all six post-update hashes and output errors across the two runs. This setting does not affect the paired timing jobs. The [small-batch update diagnostic](update_check.py) independently reconstructs the 512-table ResNet trajectories to measure the propagation of small log-probability differences.

## Recompute the records offline

The original synthetic evidence supplies the teacher hashes, student parameter hashes, chosen scales and player-hand counts. The [audit](audit_fast.py) verifies the discrete trajectory, final payoffs, order and decision counts before reusing those counts. The original and optimized CUDA results should share a trace, even if the two frameworks differ near ties. No demonstration arrays, model files, human game records or GPU are needed for offline verification.

```bash
python3 bench/fast_infer/audit_fast.py --out summary.json --csv rates.csv
python3 bench/fast_infer/plot_fast.py --pdf-dir artifacts/figures
python3 bench/fast_infer/report_fast.py --out artifacts/figures
```
