# 用主干预测概率调整记忆读写

沿用 [Tier29](TIER29.md) 的冻结模型、验证集和测试集。主干每 1024 字符、慢反馈每 4096 字符、记忆表每 32768 字符重置。阈值在本轮评分前设为 1/32。所有增益只用 Shakespeare 验证集拟合，测试时冻结。表载荷仍为 16 KiB，另计慢反馈、增益和控制字段。

## 两个独立改动

- 写入。Error29 使用 29 位桶的剩余状态 33。若上一步主干给当前已观察字符的概率低于阈值，且桶内没有保护，则给新记录临时候选资格。发生新键竞争后可多保留 12 次，仍需同值重复才能确认。慢反馈重置后的首字符没有上步概率，不触发。比较 Fixed29、Tier29 和 Error29 时容量均为 9038 条。固定阈值与固定抽样的入选比例可能不同。
- 读取。以前按是否确认拟合两个加分值。现在再按当前主干对记忆候选字符的概率是否低于阈值分组，拟合四个加分值。分组只读取原始主干概率，加分应用到慢反馈校正后的 logits。复用已有概率缓存。读取时无需知道下一字符。

## 实验

[逐项结果及增益](../../results/lm/error_results.csv)。每格为旧读取 / 新读取的 BPC，越低越好。每个主干三个种子，跨作品对六本书等权。168 项配对都下降，这些对照共享样本和检查点。旧读取有 126 项与前一轮重合，逐项完全复现。反复使用同一组文本，结果仍需在新语料验证。

|记忆表|wide 原作|wide 跨作品|Transformer 原作|Transformer 跨作品|
|---|---:|---:|---:|---:|
|Fixed29|2.283229 / 2.202181|2.726742 / 2.651378|2.453550 / 2.373675|2.818762 / 2.751443|
|Tier29|2.283215 / 2.202165|2.726760 / 2.651405|2.453508 / 2.373620|2.818773 / 2.751463|
|Error29|2.283201 / 2.202143|2.726698 / 2.651211|2.453525 / 2.373643|2.818719 / 2.751282|
|Bounded28|2.282188 / 2.197985|2.726728 / 2.651147|2.451930 / 2.370936|2.818406 / 2.751363|

优先试用 Bounded28 加四组读取。Error29 的额外写入复杂度在本轮没有明显回报。原有接口默认行为保留。CPU 单线程 wide 种子 0 的 4096 字符流式校正，预热后交替 9 轮，中位每字符 52.50 → 54.43 微秒，含慢反馈和查表，排除主干推理。

## 使用与复测

按 model、seed、mode 从 CSV 选取对应行。同一配置各书的增益相同。Bounded28 的流式用法如下，Error29 改用容量 9038 和 compact='error29'。每个新文档新建实例。Error29 裸表 step 没有预测信息，写入策略测试需用 observe 或 FeedbackStream。

```python
from taijiflow.lm.memory.addressed import FeedbackStream
stream = FeedbackStream(
    65, 9360, float(row['slow']), float(row['weak_high']),
    compact='bounded28', strong_bonus=float(row['strong_high']),
    low_bonuses=(float(row['weak_low']), float(row['strong_low'])))
```

在仓库根目录下执行。error_check 检查修订和淘汰，并用两个主干的种子 0、两种记忆表分别逐字符核对 8192 个真实文本位置的批量与流式校正。该核对复用预先计算的主干输出，仅检验记忆层。

```sh
uv run --locked tools/run.py lm error_eval /tmp/taiji_shakespeare.txt /tmp/nltk.zip /tmp/tf_million
uv run --locked tools/run.py lm error_check /tmp/taiji_shakespeare.txt /tmp/tf_million
uv run --locked tools/run.py lm error_latency /tmp/taiji_shakespeare.txt /tmp/tf_million
uv run --locked tools/run.py lm credit_check
uv run --locked tools/run.py lm horizon_check
```
