# 天凤凤凰桌十万场规则回放

2026-12-13 · [天凤牌谱使用说明](data-usage.md) · [十万场回放性能](tenhou-speed.md) · [汇总数据](../bench/results/tenhou-2026-12-13) · [回放程序](../bench/tenhou) · [原有模拟对照](benchmarks.md)

RiichiForge CPU、CUDA 和 MahJax 0.3.4 在同一批 **100,000 场**四人赤牌半庄上完成回放。按下文的牌谱解释规则，三条路径的逐局点数、终局时机均符合记录。行动者、实际选择及完整的 87 位合法动作掩码在 **65,867,380 次决策**上逐项相等。没有跳过解析失败或规则分歧的场次。

这是经过调试的回归集。我们在这批牌谱上发现并修复了两处引擎问题。若要估计未见牌谱的出错率，需要再冻结独立样本。

## 样本和覆盖

取 [hhim8826/tenhou-houou-mjai](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai) 的[固定版本](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04/data)前两个 Parquet 分片。逐文件检查 SHA-256，并对入选的每条事件流重新计算 BLAKE2b-96。184,000 条记录均来自 nanfeng，满足赤牌和半庄条件。按去重后的内容 ID 从小到大取前 100,000 场。四家首局配牌和初始宝牌指示牌组成的指纹也有 100,000 种。抽样范围限于这两个分片，不能据此认定覆盖了全库或 MahJax 作者的原始测试集。

| 统计项 | 数量 |
|---|---:|
| 原始 MJAI 事件 | 108,386,213 |
| 小局 | 1,073,054 |
| 自摸 | 363,582 |
| 荣和 | 535,967 |
| 其中双响 | 5,966 |
| 流局类记录 | 173,505 |
| 岭上摸牌 | 85,847 |
| 西入后的小局 | 6,885 |

## 分歧及处理

| 阶段 | 完整通过 | 仍需解释 |
|---|---:|---|
| 初次 CPU 和 CUDA 回放 | 99,870 | 首个分歧为支付 97 场，动作流提前结束 33 场 |
| 解释两种省略事件后，未改引擎 | 99,997 | 抢加杠时的一发计分有 3 场差异 |
| 延后清除一发 | 100,000 | 一场掩码摘要与 MahJax 不同，少询问一次过牌 |
| 修复四杠后的响应窗口 | 100,000 | 三方逐步核对全部行动座位、动作和掩码通过 |

[分阶段记录](../bench/results/tenhou-2026-12-13/stages.json)保留初次失败和复测。原生引擎共享 C++ 规则。MahJax 是另一个实现，运行时只替换随机发牌资产的生成，使用相同的牌山布局，保留原版规则推进、动作枚举和结算。各自从 MJAI 选择动作，无人读取另一引擎的策略或用下一局点数修正当前状态。

- [省略事件处理](../bench/tenhou/normalize.py)只读取牌谱。94 局在流局前缺少最后一条立直接受事件，其中四家立直 93 局，四风连打 1 局。只有下局庄家、局号、本场、供托数以及四家点数都能确认该家恰好支付 1,000 点，才补记这笔预期扣款。
- 另有 34 局提前流局，排除九种九牌、四风连打、四家立直和四杠后，依照零支付、声明时机及下局信息推断为三家荣和流局。每家必须在回放中确实能荣和。此处属于推断，MJAI 没有逐家声明。一场半庄同时出现两类省略，合计涉及 127 场。关闭这两项推断，修复后的 CPU 完整通过 99,873 场。
- [引擎修复](../src/game.cpp)限于 MahJax 兼容配置。加杠被抢时保留一发，杠成立后才清除。一人独占四杠后，别家打牌仍可触发吃碰，同时禁止第五杠。两种情形都加入了[合成回归测试](../tests/test_mahjax.cpp)。

## 证据边界

- 逐局核对局号、庄家、本场、供托、起始点数、摸牌、记录动作的合法性及支付后的四家点数，检查整场结束位置。终局流局时按规则将剩余供托归首位，原始 MJAI 未直接提供完整最终排名。
- 55,360,580 条转换动作记录加上双响的 5,966 次额外响应、三家和的 102 次推断响应、10,499,888 次过牌和 844 次流局确认，合计 65,867,380 次决策。MJAI 没有给出未选动作的完整真值。合法动作掩码用于引擎之间的比较。
- 起手牌、实际摸牌、岭上牌、已揭示的宝牌和里宝牌固定。按合法牌数补齐不可见位置。将补牌顺序反转后，所有 1,073,054 局牌山均有变化，CPU 仍全部通过，逐场统计及动作掩码滚动摘要一致。此对照不证明原始隐藏牌山已恢复。
- 事件流不能逐项验证所有役种、符数、未显示的过牌意图或每个宝牌翻开时刻。计时含数据加载和诊断，不作为吞吐结果。

## 复核

公开目录只含汇总数据。原始牌谱、索引、可回放轨迹和逐场诊断留在私有目录。使用数据前请查阅[数据集说明](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai#source-and-terms)与[天凤牌谱使用条件](https://tenhou.net/sc/raw/)。

仅用标准库检查汇总计数及摘要一致性，输出应为 `100000 1073054 65867380`。这个命令不执行回放。

```bash
python3 bench/tenhou/audit.py
```

完整复跑使用[原有 GPU 环境](benchmarks.md)和 Python 3.12，另在解析环境安装 pyarrow 20.0.0 和 orjson 3.10.18。将上述两个分片放在私有目录 `artifacts/tenhou/in`。本次使用 RTX PRO 6000 Blackwell Server Edition、JAX 0.7.2 和 MahJax 0.3.4，最终任务申请单卡、12 核、24 GiB 内存。每次准备数据时使用新目录。

```bash
set -eu
umask 077
D=artifacts/tenhou
bash bench/gpu/pin_mahjax.sh
bash bench/tenhou/execute.sh prepare "$D/in" "$D/data" --jobs 10
bash bench/tenhou/execute.sh native "$D/data" "$D/exact" --normalize --exact
bash bench/tenhou/execute.sh mahjax "$D/data" "$D/exact" --normalize --exact
cmp "$D/exact/cpu.npy" "$D/exact/mahjax.npy"
.venv/bin/python bench/tenhou/audit.py --parts "$D/data"
```

去掉 `--normalize --exact` 并更换输出目录，可保留未补记事件的首个分歧。对照不可见牌顺序时，在准备阶段增加 `--reverse-fill`，然后运行 `bash bench/tenhou/build.sh` 和 `.venv/bin/python bench/tenhou/validate.py "$D/reverse" "$D/sensitivity" --normalize`。CPU 的完整轨迹供 CUDA 和 JAX 逐步比较。汇总里的 `prompt_sha256` 标识同一份比较输入，最终通过还要求逐步比较无错且三方逐场报告一致。
