# 训练后增加关系，用少量反馈确认别名

原有住址、工作地、出生地继续使用整数地址。动态模式把新关系的英文名称用作独立的字符串地址，复用已有的写入、撤回、忽略分类器。每次更新只修改会话字典。不会修改已发布的模型权重。动态关系的回答由模板直接输出，字符语言模型没有学习新词。

在项目根目录运行下面的命令，不需要 PyTorch。

```bash
uv run --locked tools/run.py retrieval fact_answer --direct --edits dynamic "Mira's studio is in Paris." "Where is the studio of Mira?"
uv run --locked tools/run.py retrieval dynamic_check
```

## 如何确定别名

在 仓库根目录运行以下示例。Mira 的 studio 和 workshop 都在 Bern，因此第一条反馈不足以消除歧义。Hugo 的两个地点不同，系统建议向他提问。示例直接提供正确反馈，程序不会向任何人发送消息。

```python
from taijiflow.retrieval.memory.dynamic_memory import DynamicMemory

m = DynamicMemory()
for s in ["Mira's studio is in Bern.", "Mira's workshop is in Bern.",
          "Hugo's studio is in Oslo.", "Hugo's workshop is in Paris.",
          "Iris's studio is in London."]:
    m.add(s)
assert m.teach("Where is Mira's atelier?", "Bern") == 2
assert m.ask("Where is the atelier of Iris?") is None
assert m.suggest("atelier", ["Mira", "Hugo"], last=True) == "Hugo"
assert m.teach("Where is Hugo's atelier?", "Oslo") == 1
assert m.ask("Where is the atelier of Iris?") == "London"
```

每次反馈保留取值与答案一致的候选关系。当前人在任一候选上缺少记录，或反馈与全部候选矛盾时，teach 抛出 ValueError 并保留之前的候选。只有一个候选时才接受别名。后续用原关系名修订，别名读取最新值。别名只读，不能覆盖原关系名。

主动选例会遍历可用示范人物，按城市对候选关系分组。在候选等可能的假设下，期望剩余候选数等于各组大小平方和除以候选数。默认选择使该量最小的人物。只剩一次反馈时，last=True 优先选择能产生最多单元素组的人物，再比较平方和。若无法区分，返回 None。策略只看到现有记录，不读取目标别名对应关系。

## 随机选例与主动选例

20 个数据种子，每个种子 16 名示范人物和 12 名不同的查询人物。每个关系的城市独立均匀抽取。下表固定为 16 个关系、4 座城市，每种策略有 320 次别名识别和 3840 次跨人物查询。覆盖率为识别成功数除以全部别名数，尚有歧义时拒答。各预算复用相同数据，不能相加作为独立样本。

| 每个别名最多反馈次数 | 随机覆盖率 | 均衡分组覆盖率 | 末次优先唯一答案覆盖率 | 末次策略答对 / 拒答 |
|---:|---:|---:|---:|---:|
| 1 | 1.25% | 0% | 5.94% | 228 / 3612 |
| 2 | 38.44% | 82.81% | 82.81% | 3180 / 660 |
| 3 | 79.06% | 100% | 100% | 3840 / 0 |
| 4 | 95.00% | 100% | 100% | 3840 / 0 |

最多三次时，主动选例实际平均使用 2.1719 条反馈，随机使用 2.6031 条。主动选例在预算很小时也可能落后。例如只有 2 座城市且最多两次反馈时，均衡策略可能留下多个等大的候选组。相同关系数量、2 座城市、最多四次时，末次策略仍有 2/320 个别名未识别。

所有模拟反馈均正确，目标一定属于初始候选，因此正确关系不会被剔除。零错答由这些假设和拒答机制共同保证。错误反馈可能造成错误绑定。别名首次示范时锁定候选范围，需先录入目标关系。示范必须覆盖全部剩余候选，真实稀疏数据的表现未验证。

## 修订与旧知识

另用 20 组数据、每组 12 人，依次增加 16 个新关系。首次写入、修订、传闻干扰、过时撤回、当前值撤回和恢复各检查 3840 次，动态版共答对 23040/23040。固定地址版对新关系一律拒答，只在当前值已撤回时符合预期。每加一个关系检查全部 36 条旧事实，动态版 11520/11520 正确。独立回放此前的两套英文查询，分别通过 6330 和 6331 次。

这是受控的英文地点任务。支持单词人名和城市名，新关系为一至四个小写单词，并需包含至少一个原有词表以外的非保留词。用所有格或 of 结构标出关系。名称相同就视为同一关系，示范前不能自行推断同义词。新增关系占用与事实数量及别名候选数相关的会话内存，关闭会话不会自动保存。

## 复现

在 仓库根目录运行以下命令。评测覆盖 4、8、16 个关系，2、4、8 座城市及四种反馈预算。

```bash
uv run --locked tools/run.py retrieval dynamic_check
uv run --locked tools/run.py retrieval dynamic_eval
uv run --locked tools/run.py retrieval dynamic_report
```

[推理实现](../../src/taijiflow/retrieval/memory/dynamic_memory.py) · [覆盖率汇总](../../results/retrieval/dynamic_summary.csv) · [别名逐次结果](../../results/retrieval/dynamic_alias.csv.gz) · [修订记录](../../results/retrieval/dynamic_updates.csv)
