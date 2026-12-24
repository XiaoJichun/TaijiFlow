# TaijiFlow 真实文本实验 • 下一字符预测

[连续概率读取](SMOOTH.md) 对比同为四个校准参数的连续与分组方案。

[百万参数验证](MILLION.md) 包含采样间隔消融及跨作品复测。

[扩展实验与复现](LARGER.md) 覆盖 27.8 万参数、1024 字符窗口及外部历史消融。

[后续参数级持续学习实验和可直接运行的增量模型](CONTINUAL.md)

[后续优化与复现](OPTIMIZATION.md) 增加两种并行混合模型，演示现默认启用共享历史，使用 `--single-cache` 可恢复原配置。

**第一轮取舍**　这个预算下 Mamba 风格的两层模型字符预测最好，Transformer 的单次训练用时最短。分位置匹配在结构化检索上有过收益，在这里没有稳定超过普通 DeltaNet。保留为消融实验。可选的短语统计缓存让所有模型受益，需单独计入额外上下文和开销。

## 结果

BPC 为每个字符的平均负对数概率，底数 2，越低越好。± 是 3 次独立初始化的样本标准差。困惑度用 2 的平均 BPC 次方计算，只能与同种字符切分比较。训练时间为三个单线程 CPU 训练的平均秒数，三个种子并行运行。未包含验证、测试、缓存和文件写入。所有数字来自 [逐次记录](../../results/lm/results.csv) 和 [汇总](../../results/lm/summary.csv)。

|模型|参数|测试 BPC|字符困惑度|加在线记忆 BPC|训练秒数|
|---|---:|---:|---:|---:|---:|
|Transformer|50,723|2.8881 ± 0.0139|7.403|2.6237|7.99|
|Mamba 风格|50,811|2.7714 ± 0.0154|6.828|2.5102|20.83|
|DeltaNet 风格|50,785|2.8762 ± 0.0171|7.342|2.6206|12.27|
|TaijiFlow 分位置相加|50,785|2.8803 ± 0.0071|7.363|2.6206|13.23|
|TaijiFlow 分位置相乘|50,753|2.9021 ± 0.0092|7.475|2.6362|14.15|
|Mamba → Delta|50,798|2.8000 ± 0.0156|6.964|2.5449|17.06|
|Mamba → 分位置相加|50,798|2.7997 ± 0.0138|6.963|2.5461|17.32|

主对照为 delta 与 pair。它们形状、可训练参数、初始化和训练窗口完全对应。pair 的平均 BPC 比 delta 高 0.00412。追加的两种混合模型只改变第二层，差异为 −0.00027，且并非每个种子获益。追加对照在查看第一批结果后提出，属于探索性分析。三个种子和一个语料不足以支持普遍排名。生成示例仍含大量拼写错误，不用于评估通用推理能力。

## 任务与公平性

[Karpathy 的 Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) 共 1,115,394 字符。按原文顺序划分 1,003,854 / 55,770 / 55,770 字符，训练区建立 65 字符词表。校验摘要固定在 train.py。每个模型训练 1000 步，批量 16，窗口 48，随机有放回地预测 768,000 个位置。AdamW、50 步预热、峰值学习率 0.003、余弦衰减、梯度裁剪 1。所有模型用最终一步，无早停。每个种子在不同架构中使用相同的窗口索引。

验证、测试分别从空状态开始。神经网络按连续不重叠的 48 字符块评估，每段计 55,728 个预测，尾部不足一块舍弃。冻结权重的在线记忆在段内跨块保留最近 2048 个已观察的前缀和后继字符。同一前缀 h 的经验计数以如下规则混合，当前预测结束后才写入真实后继。

    p'(c) = p(c) + w [count(h,c) − count(h) p(c)] / [1 + count(h)]

验证集为每个模型和种子从前缀长度 2、4、8 和 w 为 0、0.1、0.25、0.5 中选择。测试从头建立计数。在线版可访问比基础模型长得多的历史。该提升不能归因于某一神经架构，也没有验证持续微调或永久技能保持。生成时后继来自模型自身。

## 具体实现

两层，宽度 48，独立输入与输出权重，残差、LayerNorm 和 GELU 前馈层。按混合层参数量调整前馈宽度，匹配总参数和训练字符数。不同结构的计算量和内核优化程度不同。没有匹配训练时间或 FLOPs。

- Transformer 使用双头因果注意力和旋转位置编码。
- Mamba 风格使用输入依赖的时间间隔、B、C，负对角 A、跳接和输出门，72 个内部通道和 4 维状态。对照 [Mamba 原文](https://arxiv.org/abs/2312.00752) 与 [作者实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py) 的结构。使用本地 PyTorch 循环和统一前馈骨架，并非官方模型的吞吐测试。
- DeltaNet 风格用因果深度卷积、单位化查询与键和可学习写门。参考 [Delta Rule 的并行计算](https://arxiv.org/abs/2406.06484)，训练用严格下三角系统求解；每块计算仍构造 T×T 矩阵。check.py 逐步验证前向、梯度与因果性，没有测量增量生成显存优势。
- 真实字符没有人工字段。pair 从当前和前一位置的局部特征各取 8 维，分别归一化，拼接后除以 √2，使一次内积等于两项相似度的平均。product 各取 4 维后做外积展平，使内积为两项相似度之积。两者仍以 16 维键更新同一差量矩阵。块首前一位置使用固定单位向量。这个适配只检验相邻位置的分解假设，没有假设自然语言提供唯一键或直接使用查表。
- 混合版本第一层为同一 Mamba 风格层，第二层分别为普通差量层或 pair 层。

## 运行

进入 仓库根目录，使用 Python 3.10 和 CPU PyTorch 2.6.0。随附 pair 和 mamba 种子 0 权重，演示和检查不需要下载语料。生成示例以复现训练的分块规则为目标，每步重算块内前缀。

```bash
uv run --locked tools/run.py lm demo --model pair
uv run --locked tools/run.py lm demo --model mamba --no-cache
uv run --locked tools/run.py lm check
```

重训与评估会生成 runs 下的权重和单次记录，重新写入两份结果表。

```bash
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/taiji_shakespeare.txt
uv run --locked tools/run.py lm train /tmp/taiji_shakespeare.txt
uv run --locked tools/run.py lm evaluate /tmp/taiji_shakespeare.txt
```
