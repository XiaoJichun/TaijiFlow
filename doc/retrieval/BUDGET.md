# 有限反馈容量下的记忆与纠错

[可纠错别名记忆](NOISY.md)新增可选的反馈容量。现有调用默认继续保留全部反馈。容量只计算[紧凑反馈记录](PACKED.md)中的答案和示范快照。它不限制事实字典、地址表、计数器、淘汰顺序、Python 对象或整个进程的内存。

## 使用

在 仓库根目录运行。若反馈含义通常稳定，可先用 balanced。若错误地沿用旧答案代价较高，可试 adaptive。

```python
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory
m = NoisyMemory(['Paris','Oslo','Rome','Bern'],
                feedback_bytes=4352, policy='adaptive')
m.add("Mira's studio is in Paris.")
m.teach("Where is Mira's atelier?", "Paris")
assert m.used_bytes <= m.feedback_bytes
m.save('session.json')
restored = NoisyMemory.load('session.json')
assert restored.used_bytes == m.used_bytes
```

- fifo 超出容量后删除全局最早更新的反馈。
- balanced 从占用字节最多的别名中删除最早更新的反馈。占用相同时按全局写入顺序选择，减少高频别名挤掉低频别名的情况。
- adaptive 沿用 balanced 的保留规则。按时间重算当前别名的概率，每条反馈前将 99.9% 的上一时刻概率与 0.1% 的初始先验混合，再应用反馈似然。这样曾被多次否定的候选仍有机会恢复。需要重放该别名保留的记录，计算开销随保留条数增加。普通策略继续使用增量计数。

更正同一人的反馈会替换旧记录并刷新顺序。单条超过上限时抛出 ValueError 并保留旧记录。上限在每次成功更新结束后生效。淘汰的反馈不再影响候选，之后不能单独撤回，需要重新示范。当前事实不会因此删除。如果某个别名失去所有反馈，查询会拒答。启用容量后使用版本 3 快照，包含策略和写入顺序，不能导出会丢失这些信息的 legacy 格式。无容量设置时仍按原版本保存。

## 配对实验

每个随机种子生成 64 人、16 种关系和 4 座城市的完整事实。每条反馈占 17 字节。32 轮中每轮 8 个常见别名各收到 3 条反馈，另 8 个各收到 1 条。示范人物随机抽取，可重复，10% 概率给出错误城市。第 17 轮起各组中有一半别名改为指向相邻关系，变化时刻不提供给算法。评估对象是别名是否对应正确关系。每轮每个别名只计一次。各种策略使用相同的事实与反馈顺序。

开发种子 0 至 19 比较了每步 1% 和 0.1% 的先验混合，前者对稳定关系拒答较多。以下结果来自另外 20 个种子 100 至 119。每个格子为正确 / 错误 / 拒答，各组分母为 160。

| 反馈上限与策略 | 改变后第 4 轮，变化组 | 第 4 轮，稳定组 | 第 16 轮，变化组 | 第 16 轮，稳定组 |
|---|---:|---:|---:|---:|
| 不限容量 | 0 / 148 / 12 | 160 / 0 / 0 | 102 / 6 / 52 | 160 / 0 / 0 |
| 2176 B，fifo | 112 / 1 / 47 | 123 / 2 / 35 | 114 / 0 / 46 | 119 / 0 / 41 |
| 2176 B，balanced | 80 / 5 / 75 | 148 / 0 / 12 | 138 / 0 / 22 | 150 / 0 / 10 |
| 4352 B，fifo | 12 / 33 / 115 | 155 / 0 / 5 | 149 / 0 / 11 | 155 / 0 / 5 |
| 4352 B，balanced | 42 / 66 / 52 | 160 / 0 / 0 | 158 / 0 / 2 | 160 / 0 / 0 |
| 4352 B，adaptive | 70 / 9 / 81 | 160 / 0 / 0 | 156 / 0 / 4 | 157 / 0 / 3 |

同为 4352 字节，变化组第 4 轮使用 adaptive 后少错 57 次，多答对 28 次，另多拒答 29 次。到第 16 轮，两组合计 balanced 答对 318/320，adaptive 为 313/320。若重点是快速恢复，2176 字节 fifo 在变化组第 4 轮答对最多，但稳定组仅答对 123/160。更大的容量不保证切换更快。结果仅适用于该合成反馈分布。

## 复现

```bash
# 从仓库根目录运行
uv run --locked tools/run.py retrieval budget_check
uv run --locked tools/run.py retrieval budget_eval
uv run --locked tools/run.py retrieval noisy_check
uv run --locked tools/run.py retrieval packed_check
```

[实现](../../src/taijiflow/retrieval/memory/noisy_memory.py) · [评测](../../tools/retrieval/evaluation/budget_eval.py) · [汇总](../../results/retrieval/budget_summary.csv) · [逐轮数据](../../results/retrieval/budget_runs.csv.gz)
