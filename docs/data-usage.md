# Tenhou game records · 天凤牌谱使用说明

[Third-party software](../THIRD_PARTY.md) · [Replay protocol](tenhou.md) · [Policy experiments](tenhou-policy.md) · [Performance guide](performance.md)

The [new synthetic benchmarks](fast-inference.md) use only simulated games. The Tenhou terms below concern the earlier replay and policy studies. 新增的[合成副露实验](open-ppo.md)不使用人类牌谱。下文说明早期天凤回放和策略实验的输入与使用范围。

## Source and permissions

The replay study used the first two Parquet shards of [hhim8826/tenhou-houou-mjai at revision f9a5a0d](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04/data). The records originate from Tenhou. The [dataset notice](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai#source-and-terms) grants no additional rights beyond the [original Tenhou terms](https://tenhou.net/sc/raw/).

Tenhou prohibits redistribution of game records and indices, public download services for those records, use to develop competing products, and use in services that do not require play on Tenhou, whether paid or free. Tenhou directs inquiries about general mahjong applications to [C-EGG](mailto:support@c-egg.com). Consult the original terms and obtain any necessary permission before acquiring or using the records, including for training or distributing derived models.

RiichiForge grants no license to the underlying records and makes no claim of separate authorization or endorsement by Tenhou or C-EGG. The MIT license applies to RiichiForge's original software and documentation. The restrictions on external data do not add conditions to that license.

## What the measurements used

| Stage | Input and scope |
|---|---|
| Rule regression | [100,000 four-player hanchans](tenhou.md) from the Houou tables. The same corpus helped diagnose rule bugs. |
| Behavioral cloning | [80,000 games](tenhou-policy.md) initialized the MLP, ResNet and Transformer policies used in high-win-rate benchmarks. |
| Inference | [20,000 games](deep-policy.md) were held out from policy fitting. They had already been used for rule checks. |
| Online PPO | The initialized policies sampled actions in new simulated games. The online rollout timings exclude the earlier fitting stage. |

The [public measurements](../bench/results) contain aggregate statistics, timing samples, configurations and verification hashes. The release excludes game records, game indices, player identifiers, replayable trajectories and trained weights. The CPU examples, basic self-play and [offline checks](performance.md) require no Tenhou data. Repeating the data-dependent experiments requires separately permitted inputs.

## 来源、用途与授权范围

实验使用 [hhim8826/tenhou-houou-mjai 固定版本](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04/data)的前两个 Parquet 分片。记录源自天凤。[数据集声明](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai#source-and-terms)未授予超出[天凤原始条款](https://tenhou.net/sc/raw/)的权利。

天凤禁止再分发牌谱及索引、面向不特定多数人提供牌谱下载服务、将牌谱用于开发竞争产品，或用于无需在天凤对战的服务，无论收费与否。面向一般麻将应用，请按官方说明联系 [C-EGG](mailto:support@c-egg.com)。获取和使用牌谱前，请核实相应用途所需的许可，特别是模型训练与衍生权重发布。

项目未声明已获得天凤或 C-EGG 的专项许可或背书。MIT 授权覆盖 RiichiForge 的原创软件与配套文档，不授予牌谱权利。外部数据的使用条件不改变软件的 MIT 条款。

- [规则回归](tenhou.md)使用凤凰桌四人半庄 100,000 场，调试规则时也使用了这些记录。
- [策略实验](tenhou-policy.md)从中取 80,000 场做行为克隆，初始化高和牌率实验的 MLP、ResNet 和 Transformer。另 20,000 场用于[推理评测](deep-policy.md)，仅对策略拟合留出。
- 在线 PPO 由上述初始策略在新模拟对局中自主采样。在线计时不含先前的行为克隆训练。

公开内容包括汇总统计、计时样本、配置和校验摘要。发布包不含牌谱、对局索引、玩家标识、可回放轨迹或训练权重。CPU 示例、基础自博弈及[离线复算](performance.md)均可脱离天凤数据运行。重跑依赖牌谱的实验需另行取得可用于相应用途的输入。
