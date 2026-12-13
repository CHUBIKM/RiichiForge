# RiichiForge

**在 CPU 上模拟立直麻将，也可以让数千桌自博弈和 PPO 训练常驻 NVIDIA GPU。** CPU 和 CUDA 共用一套 C++20 规则与计分源码，Python 提供统一的四人麻将环境接口。

[English](README.md) · [向量环境 API v1](docs/vector-env.md) · [性能与复现](docs/performance.md) · [系统架构](docs/architecture.md) · [版本记录](CHANGELOG.md)

**v0.6.1** · [MIT 许可证](LICENSE) · [第三方软件](THIRD_PARTY.md) · [天凤牌谱使用说明](docs/data-usage.md)

## 在 CPU 上完成第一场半庄

需要 Python 3.10 及以上版本、C++20 编译器和 CMake 3.20 及以上版本。CPU 示例只依赖原生扩展和 NumPy。以下命令适用于 Unix Shell。

```bash
git clone --branch v0.6.1 https://github.com/CHUBIKM/RiichiForge.git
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

该命令训练已有的残差策略，输出训练检查点、推理策略和指标。紧凑版 [MLP](docs/learner.md)、[ResNet](docs/deep-policy.md) 和[八位置 Transformer](docs/transformer-learner.md) 实验使用各自的策略接口。Transformer 专用路径可在捕获 CUDA Graph 前调用 `actor.fuse_transformer()` 启用。只加载可信来源的检查点。其他提供 `mahjong` 命名空间的软件包请使用单独的 Python 环境。

## 8,192 桌性能对照

![MLP、ResNet、Transformer 的学习器吞吐倍率为 1.17、1.70、1.66，端到端 PPO 吞吐倍率为 3.26、2.00、2.17。](docs/figures/ppo-comparison.zh-CN.svg)

每组在同一张 RTX PRO 6000 Blackwell 上与 [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) 原生 JAX/Optax 实现配对。左图只测两个学习器处理相同轨迹的速度，右图包含在线自博弈采集和一次 PPO 更新。点为配对倍率中位数，线段表示实测范围。

| 策略 | 和牌率 | RiichiForge 决策/秒 | 原生 JAX 决策/秒 | 端到端倍率 |
|---|---:|---:|---:|---:|
| MLP | 86.13% | 2,436,273 | 748,226 | 3.26× |
| ResNet | 84.46% | 719,535 | 360,350 | 2.00× |
| Transformer | 84.04% | 760,973 | 350,980 | 2.17× |

初始策略使用 80,000 场天凤半庄做行为克隆。在线 PPO 在新模拟对局中自主采样。[数据来源与使用范围](docs/data-usage.md)

吞吐量取五次计时的中位数，每次从同一初始策略开始。和牌率为自摸或荣和结束的小局占比。ResNet 有一桌在动作分数非常接近时产生分歧，最终点数一致。实验结论限于这些网络和测试显卡，未验证牌力或长期训练等价性。

[v0.6.0 双语报告](docs/figures/riichiforge-v0.6.0.pdf) · [实验方法与限制](docs/performance.md) · [逐轮计时](bench/results) · [XeLaTeX 源码](bench/figures)

## 规则验证与复算

RiichiForge CPU、CUDA 与 MahJax 回放了 **100,000 场天凤半庄**。直接回放通过 99,873 场，另 127 场需要依据牌谱推断省略事件。修复两处规则问题后，三方在 **65,867,380 次决策**上的行动座位、动作编号及 87 位合法动作掩码全部一致。这批牌谱参与了开发调试。[查看验证细节](docs/tenhou.md)。

使用 Python 标准库即可在 CPU 上复核图表和牌谱统计。

```bash
python3 bench/figures/build.py --check
python3 bench/tenhou/audit.py
```

复算使用汇总数据。公开文件不含牌谱、玩家索引、权重或可回放的私有轨迹。完整实验见[性能与复现指南](docs/performance.md)，原生构建、测试及性能报告规范见[贡献指南](CONTRIBUTING.md)。

## 许可证

RiichiForge 的原创软件和配套文档采用 [MIT 许可证](LICENSE)。分发副本或实质性部分时，请保留版权和许可声明。pybind11 声明见 [NOTICE](NOTICE)。项目许可不授予外部牌谱或第三方模型的使用权。[引用信息](CITATION.cff)
