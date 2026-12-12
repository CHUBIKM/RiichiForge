# RiichiForge

**用同一套 C++20 立直麻将规则驱动 CPU 模拟和 GPU 自博弈。** 可以在 Python 中运行一场半庄，也可以让数千桌四人麻将的规则推进、策略推理和 PPO 更新都在一张 NVIDIA 显卡上完成。

[English](README.md) · [架构与接口](docs/architecture.md) · [性能数据与复现](docs/benchmarks.md) · [参与开发](CONTRIBUTING.md)

在单张 RTX PRO 6000 Blackwell 上并行运行 4,096 桌时，RiichiForge 端到端 PPO 吞吐达到 [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) 接入相同 PyTorch 学习器时的 **2.75 倍**。两边 5 轮的采样轨迹和更新后参数均逐字节一致。

![4,096 桌时，RiichiForge 的规则推进、轨迹采集和端到端 PPO 吞吐分别为 MahJax 的 12.35 倍、4.39 倍和 2.75 倍。](docs/figures/mahjax-throughput.zh-CN.svg)

规则推进使用混合合法策略，采集和 PPO 使用相同的 FP32 网络。[中英双语报告（PDF）](docs/figures/riichiforge-benchmarks.pdf) · [LaTeX 源码](bench/rules/latex) · [原始计时和方法](docs/benchmarks.md)

## 先跑一个半庄

从包含 `pyproject.toml` 和 `examples/first_match.py` 的目录开始。需要 Python 3.10 及以上、C++20 编译器和 CMake 3.20 及以上。请从源码目录安装，以下命令适用于 Unix shell。首个示例只需要原生扩展和 NumPy。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/first_match.py --seed 42
```

```text
hands=13 points=[24000, 24000, 24000, 28000] ranks=[2, 3, 4, 1]
```

[示例策略](examples/first_match.py)有和牌就和，其余情况从合法动作中随机选择。每次弃牌后先收齐响应，再统一裁决。输出依次为局数、按座位列出的终局点数和从 1 开始的排名。

## 选择规则

| 配置 | CPU | CUDA | 接口 |
|---|---|---|---|
| `mahjong_soul`（默认） | 四麻、三麻 | 四麻 | 原生出牌和响应候选 |
| `mahjax_red_4p` | 四麻 | 四麻 | 赤牌、半庄、自动换局，CUDA 可直接使用 MahJax 动作编号 |

```python
import riichiforge as mj

match = mj.MatchEngine(seed=42, rules="mahjax_red_4p")
game = match.game
print(game.current_player, len(game.legal_turn_actions()))
```

三麻用 `mj.MatchEngine(seed=42, three_player=True)`。如需保留 MahJax 的每次询问，用 `CudaArena(..., rules="mahjax_red_4p")` 并调用 `reset(policy=False)`。[接口说明](docs/architecture.md)解释了候选下标和全局动作编号的区别。

安装包与规则入口均为 `riichiforge`。训练命令保留 `mahjong.rl` 命名空间，请与其他提供 `mahjong` 模块的项目分开使用虚拟环境。

## 训练策略

在同一环境中安装 PyTorch 和测试依赖。以下 CPU 示例完成一次 PPO 更新。

```bash
python -m pip install '.[rl,test]'
python -m mahjong.rl.train_ppo --device cpu --updates 1 --matches-per-update 2 --output artifacts/cpu-demo
```

GPU 训练使用 Linux、兼容的 NVIDIA 驱动、CUDA 版 PyTorch、Triton 和 NVRTC。详见[实测环境与安装](docs/benchmarks.md)。只有运行上游对照时才需要 JAX。

```bash
python -m mahjong.rl.train_device --rules mahjax_red_4p --matches 256 --minibatch 1024 --updates 1 --output artifacts/gpu-demo
python -m mahjong.rl.train_device --resume artifacts/gpu-demo/latest.pt --updates 1 --output artifacts/gpu-demo
```

新实验请使用新目录。续训时沿用检查点中保存的规则与优化器状态。设备训练入口还会写出推理权重 `public_policy.pt` 和逐轮指标 `metrics.jsonl`。请只加载可信来源的检查点。

## GPU 自博弈流水线

```mermaid
flowchart LR
    Rules["C++20 规则和计分"] --> CPU["CPU 原生牌桌"]
    Rules -->|NVRTC| GPU["CUDA 并行牌桌"]
    GPU --> Frames["本家观测和合法动作"]
    Frames --> Policy["批量推理"]
    Policy -->|动作| GPU
    Policy --> Rollout["完整半庄轨迹"]
    Rollout --> GAE["分座位计算 GAE"]
    GAE --> PPO["PPO 和 Adam"]
    PPO -->|更新权重| Policy
```

## RiichiForge 与 MahJax 性能对比

双方用相同牌山打完整四人赤牌半庄。以下是 4,096 桌的结果，计入过牌和强制动作，排除已经终局的填充步。倍率按每行的原始计时计算。

| 负载 | MahJax 0.3.4 | RiichiForge CUDA | 加速 |
|---|---:|---:|---:|
| 混合合法策略推进环境 | 107.44 万/s | 1,326.58 万/s | **12.35×** |
| 共用 PyTorch MLP 采集轨迹 | 82.39 万/s | 362.05 万/s | **4.39×** |
| 同一 MLP 采集到 PPO 和 Adam 更新 | 67.86 万/s | 186.31 万/s | **2.75×** |

各点表示预热后四轮的总决策数除以总耗时，须线表示单轮吞吐量的最小值和最大值。四档并行桌数下，端到端 PPO 吞吐为 MahJax 的 **2.63 至 2.85 倍**。在 [8,192 桌实测](bench/results/2026-12-12/pair-1030.json)中，RiichiForge 达到 **247.32 万决策/秒**，MahJax 为 **86.92 万决策/秒**。

![1,024、2,048、4,096、8,192 桌的 PPO 吞吐倍率分别为 2.64、2.63、2.75、2.85。](docs/figures/mahjax-ppo.zh-CN.svg)

**时间主要省在轨迹采集。** 4,096 桌采集同样的 16,985,788 次决策，MahJax 用时 20.62 秒，RiichiForge 用时 4.69 秒。双方学习耗时都约为 4.4 秒，四轮更新总耗时从 **25.03 秒降至 9.12 秒**。MahJax 路径包含 JAX 与 PyTorch 的 DLPack 交接。本次对照未评估牌力。

[规则引擎吞吐图](docs/figures/mahjax-environment.zh-CN.svg) · [PPO 耗时分解图](docs/figures/mahjax-time.zh-CN.svg) · [完整数据和方法](docs/benchmarks.md)

项目自己的 64 通道、16 残差块策略在独立实验中达到 **41.18 万非强制决策/秒**。该模型与配对基准的网络结构和计数方式不同。

CPU 与 CUDA 各回放了 23,296 场参考半庄，所核对的 **23,250,981 次决策**、终局点数和名次均一致。样本覆盖自动换局模式下的全部 86 个可执行动作编号，仍需补充罕见局面和逐项役种验证。可直接[查看数据](bench/results/2026-12-12)或[在无 GPU 环境下复算](docs/benchmarks.md)。

## 编译与测试

原生规则引擎可以独立于 Python 编译。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

安装上述 Python 扩展依赖后可执行 `python -m pytest -q`，不满足硬件要求的测试会跳过。

[规则源码](include/riichi) · [绑定](bindings) · [CUDA 环境](python/mahjong/rl/device) · [PPO](python/mahjong/rl/device_ppo.py) · [差分验证](bench/rules) · [第三方软件](THIRD_PARTY.md)
