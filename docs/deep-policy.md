# ResNet 与 Transformer 的天凤推理及在线 PPO 对照

2026-12-13 · [后续 Transformer 学习器优化](transformer-learner.md) · [逐轮记录](../bench/results/deep-2026-12-13) · [复算脚本](../bench/deep/audit.py) · [英语图表](figures/tenhou-deep.svg) · [MLP 对照](learner.md)

8,192 桌在线自博弈中，ResNet 的端到端吞吐达到 **71.95 万决策/秒**，是 MahJax 原生 JAX 的 **2.00 倍**。Transformer 达到 **38.42 万决策/秒**，倍率为 **1.09**。分开看学习阶段，ResNet 领先 70%，Transformer 的吞吐仍低 17%。

![RiichiForge 相对原生 JAX 的逐步推理、学习和端到端吞吐量](figures/tenhou-deep.zh-CN.svg)

图中竖线 1 表示等速，向右表示 RiichiForge 更快。点为下表的吞吐倍率，误差线为五次配对倍率的实测范围。短于点直径的线段会被遮挡。[XeLaTeX 源码](../bench/deep/figure.tex)

## 对照条件

- 每次配对在同一张 RTX PRO 6000 Blackwell Server Edition 上串行运行，两端轮换先后顺序。不同模型与批量可分配到不同物理卡。驱动 580.178.04，CUDA 12.8、PyTorch 2.8.0、MahJax 0.3.4、JAX 0.7.2。对照端在 MahJax 上以原生 JAX 和 Optax 实现同一网络与 PPO，无 PyTorch 学习器桥接。
- 沿用[天凤凤凰桌十万场](tenhou.md)的四人赤牌半庄规则。前 80,000 场中的 50,151,884 个非单选决策用于两个模型各自的三轮行为克隆。剩下 20,000 场仅用于推理对照，和牌率 83.92%。这些记录参与过规则调试。
- 两套[策略价值网络](../python/mahjong/rl/models/paired.py)都输入行动者的 37 维手牌计数与 87 位合法动作，投影成 8 个有序的 64 维向量，输出 87 个动作分数和一个价值。ResNet 有 4 个双卷积残差块，沿序列做宽度为 3 的卷积，共 207,960 个参数。Transformer 有 3 个前置 LayerNorm 编码层、4 个注意力头和 128 维前馈层，共 209,688 个参数。它们是为同口径比较设计的紧凑网络，与项目的 34 位 FiLM 残差训练器输入不同。
- 行为克隆用 BF16 自动混合精度。所有计时实验均使用 FP32，关闭 TF32。每个模型由独立 512 桌试跑选择和牌率最接近 84% 的起始策略。ResNet 的策略输出层初始倍率为 2，Transformer 为 1.5。同一架构两端共用全部起始权重与偏置。[JAX 实现](../bench/deep/bridge.py)保持卷积轴序、残差系数、归一化、注意力缩放和输出顺序一致。
- 计时前准备输入及设备缓冲区，排除编译、图捕获、预热、跨框架复制及事后摘要。每段结束时等待设备完成。完整半庄的分母包含强制动作与过牌，已终局的填充行不计。和牌率为自摸或荣和结束的小局数除以全部小局数，双响按一局计算。

## 真实牌谱推理

下表单位为百万次有效决策或观测每秒。每组数值均按 **RiichiForge CUDA / 原生 JAX** 排列。纯网络前向取五轮中位数，逐步推理按五批总决策数除以总耗时。

| 网络 | 桌数 | 纯网络前向 | 前向倍率 | 带规则的逐步推理 | 逐步倍率 |
|---|---:|---:|---:|---:|---:|
| ResNet | 512 | 1.895 / 2.485 | 0.76× | 0.221 / 0.157 | 1.41× |
| ResNet | 4,096 | 7.071 / 7.769 | 0.91× | 1.143 / 0.642 | 1.78× |
| ResNet | 8,192 | 7.944 / 8.970 | 0.89× | 1.646 / 0.835 | 1.97× |
| Transformer | 512 | 1.761 / 2.633 | 0.67× | 0.217 / 0.155 | 1.40× |
| Transformer | 4,096 | 2.982 / 5.732 | 0.52× | 0.734 / 0.590 | 1.24× |
| Transformer | 8,192 | 3.194 / 6.375 | 0.50× | 0.962 / 0.761 | 1.26× |

[纯前向](../bench/tenhou/inference.py)从留出集抽取 256 批观测，连续发起 256 次调用后同步，逐元素检查 88 个输出。CUDA Graph 包含输入写入和输出保留，JAX 使用 JIT。逐步推理包含观测、网络、动作掩码、记录动作的对数概率和价值计算、规则推进。动作来自真实牌谱，核对每桌决策数、小局数、终局得分和累计输出。512 桌共 2,560 场。4,096 和 8,192 桌分别计时 20,480 和 40,960 场次，均覆盖全部留出集，循环使用的牌谱计入工作量。两种模型的纯前向均由原生 JAX 领先，加入环境后 CUDA 的规则推进弥补了差距。

## 实际自博弈的学习与端到端吞吐

[在线实验](../bench/deep/train.py)使用新牌山，两个引擎根据网络分数和同一份 Gumbel 噪声独立选动作，不喂入牌谱动作。每个批量用同一初始化预热一次，再重置参数与 Adam 状态重复五次单次更新。每次都重新执行在线采集。该协议测量固定工作量的运行波动。下表单位为百万有效决策/秒，按 **RiichiForge CUDA / 原生 JAX** 排列。各后端分别取中位数，倍率取同轮比值中位数。

| 网络 | 桌数 | 在线和牌率 | PPO 学习 | 学习倍率 | 端到端训练 | 端到端倍率 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet | 512 | 83.64% | 1.202 / 0.686 | 1.76× | 0.181 / 0.118 | 1.54× |
| ResNet | 4,096 | 84.24% | 1.255 / 0.736 | 1.70× | 0.617 / 0.334 | 1.85× |
| ResNet | 8,192 | 84.46% | 1.265 / 0.743 | 1.70× | 0.720 / 0.360 | 2.00× |
| Transformer | 512 | 82.83% | 0.616 / 0.709 | 0.87× | 0.162 / 0.128 | 1.28× |
| Transformer | 4,096 | 83.70% | 0.622 / 0.747 | 0.83× | 0.342 / 0.307 | 1.11× |
| Transformer | 8,192 | 84.04% | 0.620 / 0.748 | 0.83× | 0.384 / 0.351 | 1.09× |

**学习阶段**严格共用同一个 CUDA 采集缓冲区，含旧策略对数概率、价值、点数、庄家与相同的两轮样本排列。两端都做压紧、分座位 GAE、优势标准化、旧策略概率复算、反向传播、全局梯度裁剪和 Adam。每次决策只计一次。采样与学习器之间不计复制时间。超参数为每批 8,192 个样本、两轮 PPO、学习率 0.0003、折扣 1、GAE 系数 0.95、策略与价值裁剪 0.2、熵系数 0.01、梯度范数上限 0.5。尾批按真实行数求平均。

**端到端**由各自的环境采集、各自的学习器更新，包含网络前向、采样、环境步和上述全部训练步骤。两端共用起始牌山、庄家和后续发牌序列。MahJax 在步函数中根据密钥生成牌山，CUDA 在换局时洗牌并加载对应的对照牌山。额外的同缓冲区 JAX 学习计时不叠加到端到端时间。

| 8,192 桌 | CUDA 采集 / 学习秒数 | JAX 采集 / 学习秒数 | 配对端到端倍率范围 |
|---|---:|---:|---:|
| ResNet | 3.212 / 4.240 | 7.676 / 7.201 | 1.993–2.010× |
| Transformer | 5.572 / 9.059 | 8.507 / 7.504 | 1.092–1.095× |

### 数值与轨迹

- 两种模型合计六组实验中，除 ResNet 的 8,192 桌配置外，两个引擎的离散轨迹全部一致。该配置有 8,191 场完全一致，所有 8,192 场最终得分一致。[重放分歧](../bench/results/deep-2026-12-13/resnet/trace_check.json)复现了两个动作与一个观测差异。首处分歧的两个候选动作加噪后分差在两端分别为 +2.38×10⁻⁷ 和 −2.38×10⁻⁷，选择了不同动作。未删除这个样本或重新挑选种子。
- 学习器对照使用同一份采集结果，单步检查包含一个 17 行尾批和一个完整小批量。数值摘要见逐轮 JSON。即使离散轨迹相同，卷积、注意力与优化器的浮点归约也可能使更新后的参数不同。8,192 桌完成两轮训练后，使用同一缓冲区的 CUDA 与 JAX 更新权重均方根差分别为 0.00310 和 0.00283。没有验证长期收敛等价性。

## CUDA 优化与负结果

[GraphPPO](../python/mahjong/rl/mlp_ppo.py)保留 CUDA Graph、融合 PPO 输出导数、全局梯度裁剪和连续 Adam 存储，用 CUDA 自动微分计算主干梯度。专用 [CUDA 内核](../python/mahjong/rl/models/short_ops.cu)处理 8 个位置的卷积窗口、梯度折叠、注意力反向以及 64 维 LayerNorm 参数梯度。采集网络始终使用相同的标准前向，专用算子只在学习时启用。

下表为 8,192 桌同一策略的 CUDA 学习吞吐，单位为百万决策/秒。每个变体都重新与原生 JAX 配对。

| 网络 | 通用主干 | 专用卷积或注意力反向 | 再加归一化参数归约 | 最终 / 通用 |
|---|---:|---:|---:|---:|
| ResNet | 0.476 | 1.265 | 不适用 | 2.66× |
| Transformer | 0.315 | 0.504 | 0.620 | 1.97× |

- 原始 cuDNN 残差路径多次运行后出现参数差异。改为显式卷积窗口、矩阵乘法与分块权重梯度归约后，正式复测中同一输入得到相同的权重摘要。
- 尝试同时替换注意力前向与反向时，8,192 行检查中有 3 个 ReLU 输入跨过零点，更新后的权重最大绝对差达 4.44×10⁻⁴，[未通过 10⁻⁴ 的检查](../bench/results/deep-2026-12-13/transformer/rejected-forward.json)。最终保留标准注意力前向，反向在每个线程束内重算单头概率及三个输入梯度。
- [Transformer 内核计时](../bench/results/deep-2026-12-13/transformer/profile.json)在只优化注意力反向后测得，7 次归一化参数梯度合计约 1.69 毫秒，占该小批量 GPU 内核时间约 24%。用分块归约优化这一步后重新执行全部配对测试。内核计时为重复播放同一完整小批量的诊断结果，不代表端到端速度。

## 512 桌连续更新检查

| 网络 | 有效决策 | 和牌率 | 学习 M/s（CUDA / JAX） | 倍率 | CUDA 采集与学习 M/s |
|---|---:|---:|---:|---:|---:|
| ResNet | 1,666,840 | 84.10% | 1.221 / 0.690 | 1.77× | 0.198 |
| Transformer | 1,773,614 | 82.71% | 0.604 / 0.699 | 0.86× | 0.161 |

预热一次后连续执行五次更新。CUDA 策略自主采样并保留参数与 Adam 状态。每轮把当前参数、动量、步数与相同数据交给 JAX 独立计算一次，JAX 的结果不用于下一次采集。此项检查只对学习阶段配对，完整端到端倍率使用上面的独立采集实验。

最终 CUDA 卷积、注意力反向和归一化归约均在 1、17 和 256 行的合成输入上核对前向与梯度。Compute Sanitizer memcheck 报告 0 个错误。

## 复算、使用及复跑

用标准库核对计时和输入摘要。图表构建还需要 XeLaTeX、项目字体及 Poppler。

```bash
python3 bench/deep/audit.py --out /tmp/deep-policy.json
python3 bench/deep/plot.py
```

将新网络接入 CUDA 学习器时，先指定 FP32 和网络结构，再捕获计算图。同一个学习器实例可以连续接收新轨迹。不要在捕获后替换模块、切换精度或移动参数。

```python
import torch
from mahjong.rl.models.paired import TilePolicy
from mahjong.rl.mlp_ppo import GraphPPO

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
kind = "transformer"  # or "resnet"
actor = TilePolicy(kind).cuda()
actor.specialize(split_norm=(kind == "transformer"))
learner = GraphPPO(actor, capacity=6_000_000)
# Chronological [T,N,128] rollouts from collect_torch, with padding zeroed.
# orders contains two permutations over the compact valid rows.
losses, drift, count = learner.update(buf, pay, dealer, orders)
```

完整复跑使用[天凤起始策略实验](tenhou-policy.md)中私有的观测、动作和牌山目录。以下为单 GPU 分配内的命令。每个模型单独训练。使用新输出目录并为每组保留一份汇总记录。硬件相关浮点差异可能改变采样和吞吐。

```bash
set -eu
P=artifacts/tenhou/policy
R=artifacts/tenhou/deep
for k in resnet transformer; do
    for mode in bc score train; do
        bash bench/deep/run.sh "$P" "$R" "$k" "$mode"
    done
    bash bench/deep/run.sh "$P" "$R" "$k" train --special
    for mode in tune profile_step continuous; do
        BATCHES=512 bash bench/deep/run.sh "$P" "$R" "$k" "$mode"
    done
done
bash bench/deep/run.sh "$P" "$R" transformer train --special --norm
BATCHES=8192 bash bench/deep/run.sh "$P" "$R" resnet trace_check
python3 bench/deep/audit.py --root "$R"
```

训练文件名中，`train` 使用通用主干，`special` 增加专用卷积或注意力反向，`norm` 额外启用 LayerNorm 参数梯度分块。主表采用 ResNet 的 `special` 和 Transformer 的 `norm`。原始牌谱、轨迹和权重不进入公开目录。
