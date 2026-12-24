# 记录缺失或反馈有误时学习别名

[可选的反馈容量与版本 3 快照](BUDGET.md)

[版本 2 压缩格式、迁移与耗时测试](PACKED.md)

上一版[精确交集](DYNAMIC.md)适合完整、可靠的示范。它一旦排除正确关系，后续答案就无法恢复这个候选。新增的 NoisyMemory 保留全部候选，支持改正、撤销和保存示范。两者使用相同的受控英文事实解析器。新模式通过 Python 接口启用，不改变旧版默认行为。

## 最小示例

进入 仓库根目录后可直接运行 `uv run --locked tools/run.py retrieval noisy_check`。下面的代码只依赖标准库。

```python
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory

m = NoisyMemory(['Paris', 'Oslo', 'Rome', 'Bern'])
for name in ['Mira', 'Hugo', 'Iris', 'Lina']:
    m.add(f"{name}'s studio is in Paris.")
    m.add(f"{name}'s workshop is in Oslo.")
m.add("Lina's studio is now in Bern.")

for name in ['Mira', 'Hugo', 'Iris']:
    m.teach(f"Where is {name}'s atelier?", 'Paris')
assert m.ask("Where is Lina's atelier?") == 'Bern'
m.save('session.json')
restored = NoisyMemory.load('session.json')
assert restored.ask("Where is Lina's atelier?") == 'Bern'
```

用 `m.suggest('atelier', people)` 选择下一位示范人物，返回 None 表示没有可用的新增信息。用 `m.posterior('atelier')` 查看分布，None 键表示没有对应关系。重复提交同一人物和别名会用当前事实和新答案替换原示范。用 `m.forget('atelier','Mira')` 撤销一条示范，已写入的事实不变。

保存是显式操作。JSON 包含明文事实、历史示范快照和参数设置，保存到同一路径会替换旧文件。载入时使用本仓库的既有关系和编辑权重重新计算别名，不在快照中保存模型文件。请使用相同版本的权重。事实更新会改变查询结果，过往反馈按示范当时的事实解释。每条示范都存一份可见关系的快照，存储量随示范和关系数量增长。

## 计算方法

设可能的城市共 K 个，反馈错误率为 e。若某个关系有记录，观察到正确城市的概率为 1−e，其他城市各为 e/(K−1)。记录缺失、记录超出配置城市集合或别名与所有关系无关时，采用均匀概率 1/K。逐人累计对数似然，归一化后只有某个具体关系的概率达到 0.95 才绑定。这个阈值基于模型假设，实际正确率没有保证。城市集合需预先配置，不接受集合外的教学答案。

主动选例最大化下一次回答与候选关系之间的互信息，等于预测答案的熵减去给定候选时的平均条件熵。默认给各关系和无对应关系的假设相同先验。保守配置 `unknown_prior=.5` 单独分配一半先验给无对应关系。旧模式在示范完整且可信时更省反馈。

## 独立随机流上的结果

固定 16 个候选关系、4 座城市、16 位示范人物。每项为 20 个随机种子 × 16 个别名，共 320 次识别。表中每格依次为正确、误绑、拒答。比较的是别名对应的真实关系，碰巧城市相同不能算识别正确。预算上限为 6 次反馈，旧版在候选唯一或找不到完整示范时提前结束，另外三种方法在这批数据中均使用 6 次。

| 条件 | 旧版交集 | 概率更新＋随机选例 | 概率更新＋主动选例 | 主动选例＋保守先验 |
|---|---:|---:|---:|---:|
| 完整且全部正确 | 320 / 0 / 0 | 317 / 0 / 3 | 320 / 0 / 0 | 320 / 0 / 0 |
| 约 10% 反馈错误 | 261 / 59 / 0 | 257 / 1 / 62 | 297 / 0 / 23 | 198 / 0 / 122 |
| 约 50% 记录缺失 | 0 / 0 / 320 | 80 / 0 / 240 | 301 / 0 / 19 | 266 / 0 / 54 |
| 两种干扰同时存在 | 0 / 0 / 320 | 58 / 0 / 262 | 204 / 1 / 115 | 149 / 1 / 170 |
| 首条错误，其余正确 | 0 / 317 / 3 | 238 / 0 / 82 | 320 / 0 / 0 | 0 / 0 / 320 |

在两种干扰同时存在时，默认主动策略用 10 次反馈得到 266 / 0 / 54，用 16 次得到 280 / 0 / 40。预算充足时随机策略也能使用全部示范，主动选择的收益主要在反馈受限时。干净数据上旧版平均只用 2.18 次就全部识别正确。

另用均匀随机答案模拟无对应关系的别名，保留约一半记录。六次反馈后，默认主动策略误绑 11/320，保守策略误绑 2/320，其余均拒答。保守策略面对首条错误时要到 10 次反馈的检查点才能全部答对。

本轮使用种子 0 至 19 做初测，再用 100 至 119 报告结果。不同预算复用同一条历史。所有配置的概率模型固定假设 e=0.1。缺失独立随机产生，模拟反馈可引用本地缺失的真实值。实验未覆盖持续恶意反馈、相关错误、城市严重不均衡或开放域语义推断。首条出错实验考察后续证据能否纠正方向，另有单元测试验证已绑定错误关系后可以通过更正示范解除误绑。

## 复现

```bash
# 从仓库根目录运行
uv run --locked tools/run.py retrieval noisy_check
uv run --locked tools/run.py retrieval noisy_eval
uv run --locked tools/run.py retrieval dynamic_check
```

[实现](../../src/taijiflow/retrieval/memory/noisy_memory.py) · [评测](../../tools/retrieval/evaluation/noisy_eval.py) · [汇总结果](../../results/retrieval/noisy_summary.csv) · [逐种子记录](../../results/retrieval/noisy_runs.csv.gz)
