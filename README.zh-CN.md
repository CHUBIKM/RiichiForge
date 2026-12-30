# RiichiForge

**在 CPU 上模拟立直麻将，也可以让数千桌自博弈和 PPO 训练常驻 NVIDIA GPU。** CPU 和 CUDA 共用一套 C++20 规则与计分源码，Python 提供统一的四人麻将环境接口。

[English](README.md) · [向量环境 API v1](docs/vector-env.md) · [性能与复现](docs/performance.md) · [系统架构](docs/architecture.md) · [版本记录](CHANGELOG.md)

[最新发布版 v0.8.0](https://github.com/CHUBIKM/RiichiForge/releases/tag/v0.8.0) · [MIT 许可证](LICENSE) · [第三方软件](THIRD_PARTY.md) · [天凤牌谱使用说明](docs/data-usage.md)

## 在 CPU 上完成第一场半庄

需要 Python 3.10 及以上版本、C++20 编译器和 CMake 3.20 及以上版本。CPU 示例只依赖原生扩展和 NumPy。以下命令适用于 Unix Shell。

```bash
git clone --branch v0.8.0 https://github.com/CHUBIKM/RiichiForge.git
cd RiichiForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/first_match.py --seed 42
```

该种子的预期结果如下。点数和名次按座位排列，第一名记为 1。

```text
hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]
```

## 并行推进 32 桌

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

示例在每桌选择第一个合法动作。动作掩码形状为 `[32, 87]`。在 GPU 上使用 `device="cuda"` 和 `mask.long().argmax(dim=1)`。可运行[向量环境示例](examples/vector_env.py)，体验随机合法动作采样、状态快照与恢复。

| 任务 | 入口 |
|---|---|
| 四人赤牌，自动换局 | `rf.make("red_4p")` |
| 雀魂四人规则 | `rf.make("mahjong_soul")` |
| CPU 三人麻将 | `rf.MatchEngine(three_player=True)` |
| 指定首局牌山、按桌重置、奖励和训练专用信息 | [向量环境接口说明](docs/vector-env.md) |

向量环境使用全局动作编号，底层对局引擎使用回合动作和响应候选，两套编号不同。启用自动重置时，终局结果属于刚结束的对局，返回的观测属于新对局。

## 在 GPU 上训练

使用 Linux、支持 CUDA 的 PyTorch、Triton 和 NVRTC。可参考[实测环境与安装步骤](docs/benchmarks.md)。在仓库根目录执行以下命令，新训练使用空输出目录。

```bash
python -m pip install '.[rl]'
python examples/vector_env.py --device cuda
python -m mahjong.rl.train_device --rules mahjax_red_4p --matches 256 --minibatch 1024 --updates 1 --output artifacts/gpu-demo
python -m mahjong.rl.train_device --resume artifacts/gpu-demo/latest.pt --updates 1 --output artifacts/gpu-demo
```

示例训练残差策略，输出检查点和指标。只加载可信来源的检查点。其他提供 `mahjong` 命名空间的软件包请使用单独的 Python 环境。

## 单卡合成自博弈

RiichiForge v0.7.0 新增紧凑型 MLP 和 ResNet 的 [FP32 推理快照](bench/fast_infer/README.md)。固定批量时，先用 `policy.capture(batch_size)` 捕获计算图，每次更新权重后通过 `policy.refresh_(model)` 刷新。Transformer 沿用[短序列融合内核](docs/transformer-learner.md)。

[启发式教师](bench/open_bc/teacher.cpp)从零生成 **24,576 场半庄**。其中 20,480 场用于行为克隆，另 4,096 场整场留出用于推理。计时期间，网络自主决定出牌、副露和和牌。复现该负载无需人类牌谱或预训练权重。

![512、4,096 和 8,192 桌的前向推理、同轨迹 PPO 学习和端到端吞吐倍率](docs/figures/fast-infer.zh-CN.svg)

### 8,192 桌吞吐对比

每组在同一张 RTX PRO 6000 Blackwell 上与 [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) 及本项目的原生 JAX/Optax 学习器配对。倍率大于 1× 表示 RiichiForge 更快。预热后重复五次，取配对倍率的中位数。

| 模型 | 和牌率 | 副露率 | 纯推理 | PPO 学习 | 自博弈采集与更新 |
|---|---:|---:|---:|---:|---:|
| MLP | 86.29% | 35.00% | 1.075× | 1.171× | 3.415× |
| ResNet | 84.93% | 36.49% | 1.223× | 1.714× | 2.088× |
| Transformer | 87.73% | 38.36% | 1.716× | 1.669× | 2.229× |

推理使用 256 批留出观测，学习阶段的两个后端共用完全相同的轨迹。最后一列包含各端独立采集和一次 PPO 更新，每次计时前重置参数和 Adam 状态。副露率按每名玩家每小局是否至少副露一次计算。

8,192 桌 Transformer 有一桌动作与终局点数不同。512 桌 ResNet 优化前后的动作与得分一致，更新后参数的相对 L2 差为 0.436%。这些数据仅衡量所测配置下的吞吐，未验证牌力和长期训练等价性。

[实验方法与限制](docs/fast-inference.md) · [逐轮计时](bench/results/fast-infer-2026-12-14) · [复现命令](bench/fast_infer/README.md) · [早期天凤实验](docs/figures/riichiforge-v0.6.0.pdf)

## 连续训练、多卡扩展与跨架构验证

RiichiForge v0.8.0 新增保留优化器状态的连续 PPO 训练验证、单节点多卡数据并行 PPO，以及在 RTX 4090（Ada Lovelace，SM 8.9）上的跨架构实测：

- **连续 PPO 训练**（[报告](docs/continuous-ppo.md)）：在 RTX PRO 6000 上保留参数与 Adam 动量连续更新，8,192 桌下 ResNet 与 Transformer 端到端持续吞吐分别为原生 JAX 的 **2.332×** 和 **2.393×**，并通过跨进程断点续训哈希核验与 KL 正则敏感性对照。
- **多卡扩展实测**（[报告](docs/multi-gpu-scaling.md) · [多卡复现步骤](bench/scaling/REPRODUCE.md)）：在无 NVLink（PCIe + SHM）的 4 × RTX 4090 节点上，`ParallelPPO` 每卡 4,096 桌（共 16,384 桌）的弱扩展效率达 **Transformer 94.1%（96.7 万/秒）、ResNet 93.8%（151.2 万/秒）、MLP 86.6%（682.2 万/秒）**；总计 4,096 桌四卡强扩展加速 **3.08× / 2.78× / 1.29×**。全部 72 轮多卡更新跨卡参数与 Adam 矩 SHA-256 100% 一致。
- **跨 GPU 架构同卡配对**（[报告](docs/cross-architecture.md)）：在单张 RTX 4090 上，512 和 4,096 桌全部三种模型共 **30/30 次端到端配对均领先 MahJax 0.3.4 + 原生 JAX（1.200× – 2.781×）**。即使大批量纯前向与 ResNet 学习器在 4090 上由 JAX 领先，设备常驻自博弈采集（1.689× – 3.103×）仍保证端到端稳健胜出。8,192 桌在双框架同驻时触及 24 GB 显存上限 OOM。

## 规则验证与复算

在独立的规则回归实验中，RiichiForge CPU、CUDA 与 MahJax 回放了 **100,000 场天凤半庄**。直接回放通过 99,873 场，另 127 场需要依据牌谱推断省略事件。修复两处规则问题后，三方在 **65,867,380 次决策**上的行动座位、动作编号及 87 位合法动作掩码全部一致。这批牌谱参与了开发调试。[查看验证细节](docs/tenhou.md)。

使用 Python 标准库即可在 CPU 上复核图表和牌谱统计。

```bash
python3 bench/figures/build.py --check
python3 bench/continuous/audit_continuous.py
python3 bench/scaling/audit_scaling.py
python3 bench/cross_arch/audit_cross_arch.py
python3 bench/fast_infer/audit_fast.py
python3 bench/tenhou/audit.py
```

复算使用汇总数据。公开文件不含牌谱、玩家索引、权重或可回放的私有轨迹。完整实验见[性能与复现指南](docs/performance.md)，原生构建、测试及性能报告规范见[贡献指南](CONTRIBUTING.md)。

## 许可证

RiichiForge 的原创软件和配套文档采用 [MIT 许可证](LICENSE)。分发副本或实质性部分时，请保留版权和许可声明。pybind11 声明见 [NOTICE](NOTICE)。项目许可不授予外部牌谱或第三方模型的使用权。[引用信息](CITATION.cff)
