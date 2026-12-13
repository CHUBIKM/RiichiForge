# Transformer CUDA 学习器与 MahJax 原生 JAX

2026-12-14 · [计时记录](../bench/results/transformer-2026-12-14) · [复算脚本](../bench/transformer/audit_tx.py) · [上一版深度策略对照](deep-policy.md) · [English plot](figures/tenhou-transformer.svg)

在 RTX PRO 6000 Blackwell 上，8,192 桌同一份在线自博弈数据的 PPO 学习时间从 **9.032 秒降至 4.519 秒**，原生 JAX/Optax 用时 **7.524 秒**。融合版的配对吞吐倍率为 **1.66×**。继续采集新对局并保留 Adam 状态，五次更新的总吞吐倍率也是 **1.66×**。

![Transformer 固定轨迹学习耗时和在线配对吞吐量](figures/tenhou-transformer.zh-CN.svg)

左图为每次更新的中位时间，各行依次加入优化，末行为独立的 JAX 对照。右图按五批新决策的总数除以总耗时计算。水平线表示五轮实测范围，短于点直径时不可见。[XeLaTeX 源码](../bench/transformer/figure.tex)

## 同一缓冲区的 PPO 学习

使用[既有 Transformer](../python/mahjong/rl/models/paired.py)，共 209,688 个参数，3 个编码层，每层 8 个位置、4 个注意力头、64 维隐状态和 128 维 FFN。策略由天凤凤凰桌 80,000 场预训练。学习样本由策略在新牌山上自主采样，不强制和牌。每个规模重新生成上一轮配对实验的轨迹，核对初始权重、离散轨迹、终局得分、样本排列和有效决策数。

| 桌数 | 和牌率 | 有效决策 | 上版 CUDA | 原生 JAX | 融合 CUDA | CUDA / JAX 配对倍率 [最小, 最大] |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 82.83% | 348,143 | 598,797 | 685,232 | 1,189,980 | 1.74 [1.73, 1.77] |
| 4,096 | 83.70% | 2,802,918 | 622,270 | 745,060 | 1,245,652 | 1.67 [1.67, 1.67] |
| 8,192 | 84.04% | 5,621,030 | 622,357 | 747,047 | 1,243,934 | 1.66 [1.66, 1.67] |

单位为有效决策/秒。每个输入计一次，两个 PPO epoch 不重复计入分子。每个规模在同一张卡上轮换运行五种配置，预热一次后测五次。每次从相同权重和空 Adam 状态出发。计时包含压紧、分座位 GAE、归一化、完整旧策略概率复算、两个 epoch 的前反向、裁剪和 Adam。排除采集、编译、图捕获、预置排列、输入传输和事后哈希。各列取中位数，倍率取配对比值的中位数。原生 JAX 使用项目的 [MahJax + Optax 对照](../bench/rules/online.py)，在相同显存数据上执行。

## 逐项加入优化

| 8,192 桌版本 | 学习秒数 | 中位吞吐，百万决策/秒 |
|---|---:|---:|
| 原 CUDA 学习器，含上一轮的注意力反向和 LayerNorm 参数归约 | 9.032 | 0.622 |
| 加入短序列注意力前向 | 6.111 | 0.920 |
| 再加入投影与 FFN 优化 | 5.286 | 1.063 |
| 再融合残差与归一化 | 4.519 | 1.244 |
| 原生 JAX/Optax | 7.524 | 0.747 |

- **注意力前向**。一个线程束处理完整的 8×16 单头，寄存器内计算分数、Softmax 和输出投影前的加权值。输入、输出、累加及参数为 FP32。通用矩阵乘法和 cuDNN 的 TF32 开关关闭。注意力内部为复现此卡 PyTorch SDPA 的 FastF32 运算顺序，显式使用三次 TF32 MMA 组合高位和残差，分别累加两个 8 维片段。它与普通单次 TF32 乘法的舍入行为有区别。参考 [CUTLASS FastF32](https://github.com/NVIDIA/cutlass/blob/v3.9.2/include/cutlass/gemm/warp/mma_tensor_op_fast_f32.h)。
- **FFN 与投影**。使用带偏置及 ReLU 的矩阵乘法，反向将 ReLU 掩码与偏置分块归约合并，直接生成输入梯度和权重梯度矩阵乘法所需的数据。QKV 和输出投影共用分块归约。另测 64 路权重梯度分割，整个小批量内核时间由 2.950 增至 2.977 毫秒，保留为实验开关。
- **归一化**。一次读入残差分支，直接写出相加结果、归一化结果、均值和逆标准差。16 个线程处理一行，按四元素分组进行 Welford 归约，遵循 [PyTorch 2.8 LayerNorm](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu) 的归约顺序。反向使用已保存的统计量与分块参数梯度。

[CUDA 源码](../python/mahjong/rl/models/short_ops.cu) · [自动微分封装](../python/mahjong/rl/models/short_ops.py)。512 桌真实轨迹的首个完整小批量重复重放 15 次，GPU 内核时间总和由 5.451 降至 2.950 毫秒。三层注意力前向合计由 1,546 降至约 55 微秒。这一诊断衡量图内核耗时，整体性能以上表为准。

## 持续训练与端到端复核

[连续实验](../bench/learner/live.py)先预热更新一次，接着连续五次在线采集与学习，每轮同步策略参数、Adam 步数和两组动量。原生 JAX 在相同数据和优化器状态上执行一次独立参考更新，CUDA 更新用于产生下一轮策略。此项只比较学习阶段，不能据此推断两条独立优化轨迹长期等价。

| 桌数 | 五批有效决策 | 和牌率 | CUDA 决策/秒 | JAX 决策/秒 | 总吞吐比 |
|---:|---:|---:|---:|---:|---:|
| 512 | 1,743,063 | 83.16% | 1,223,443 | 704,262 | 1.74× |
| 4,096 | 14,001,418 | 83.27% | 1,240,110 | 746,447 | 1.66× |
| 8,192 | 28,101,457 | 82.54% | 1,240,139 | 747,789 | 1.66× |

另在 8,192 桌运行[完整单次 PPO 更新](../bench/deep/train.py)。两个环境使用相同起始模型、牌山、Gumbel 噪声及样本排列，独立选择动作并各自更新。预热一次，重置后重复测五次。CUDA 采集和学习中位数分别为 2.896 和 4.490 秒，原生 JAX 为 8.508 和 7.507 秒。总吞吐分别为 **760,973 和 350,980 决策/秒**，配对倍率 **2.17×**，实测范围 2.15–2.17×。各阶段和总吞吐独立取中位数。

## 数值与限制

- 上一轮的注意力前向会使个别 ReLU 输入跨过零。本轮在相同留出样本的 1、17、512、4,096、8,192 行测试中，每层注意力和最终 88 个输出均与原版逐位相同。梯度相对二范数误差最大为 4.38×10⁻⁷。Compute Sanitizer memcheck 在合成输入的前反向检查中报告 0 个错误。
- 三个固定轨迹规模下，仅替换注意力前向时，全部损失与最终权重摘要和旧版相同。加入 FFN 后浮点归约顺序改变，再融合归一化没有进一步改变这两项摘要。8,192 桌累计 1,374 步 Adam 之后，新版相对旧版的参数最大绝对差为 0.02289，均方根差为 0.002834。JAX 相对旧版分别为 0.02705 和 0.002825。
- 结果限于 RTX PRO 6000 Blackwell Server Edition、CUDA 12.8、PyTorch 2.8.0、MahJax 0.3.4 和 JAX 0.7.2。针对 8 个位置和 4 个头的专用实现不代表长序列或大模型效果，也没有测试牌力。

## 使用与复现

显式启用新的短序列路径，保留其他模型的默认配置。在加载预训练权重后、创建学习器和捕获图之前设置，后续保持相同设备和流。

```python
import torch
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.mlp_ppo import GraphPPO

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
actor = TilePolicy("transformer").cuda()
actor.fuse_transformer()
learner = GraphPPO(actor, capacity=6_000_000)
# buf, pay, dealer and orders follow the existing GraphPPO format.
losses, drift, count = learner.update(buf, pay, dealer, orders)
```

普通 CPU 可用标准库复算。重绘图表另需 XeLaTeX 与 Poppler。

```bash
python3 bench/transformer/audit_tx.py --out /tmp/transformer.json
python3 bench/transformer/plot_tx.py
```

GPU 复跑沿用[上一版的私有模型和牌谱准备](deep-policy.md)。固定实验依赖相同的策略权重和软件环境，脚本会核对原始轨迹和排列摘要。使用新的私有输出目录，在 GPU 分配内从仓库根目录执行。

```bash
set -eu
P=artifacts/tenhou/policy
T=artifacts/tenhou/deep/transformer
R=artifacts/tenhou/transformer-run
bash bench/transformer/run.sh "$T" "$R" capture_data
bash bench/transformer/run.sh "$T" "$R" measure_tx
bash bench/transformer/run.sh "$T" "$R" online_tx live
BATCHES=8192 bash bench/transformer/run.sh "$T" "$R" online_tx e2e
BATCHES=512 bash bench/transformer/run.sh "$T" "$R" validate_tx "$P"
BATCHES=512 bash bench/transformer/run.sh "$T" "$R" profile_tx baseline attention ffn norm full split
python3 bench/transformer/audit_tx.py --root "$R"
```

Slurm 记录为 1240（采集）、1248 和 1250（内核分析）、1251 和 1252（固定更新）、1253（连续训练）、1254（端到端）、1255（数值及显存检查）。公开文件只包含汇总、代码与图表。
