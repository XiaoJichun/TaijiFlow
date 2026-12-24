# 关系变化后如何分配有限反馈

当系统能自行选择核验哪个别名、向哪个示范人物取样时，先给每个别名一次核验机会。剩余反馈逐条分配给当前最不确定的别名。不确定度定义为 1 减去最大后验概率，包含“无对应关系”的可能。再用已有的[互信息选例](NOISY.md)挑选人物。每得到一个答案即更新记忆，下一问使用更新后的概率。若只关心核验哪些别名，可以关闭互信息选例以节省计算。

## 实验

沿用[自适应记忆](BUDGET.md)，所有策略每轮严格使用 32 次反馈和 4352 字节反馈记录上限，置信度门槛仍为 0.95。临时计算、人物事实和程序内存不计入该上限。20 个新种子 200 至 219，每条流 32 轮，有 64 个人物、4 座城市、16 个别名。模拟反馈的错误率为 10%。各策略共享每轮出错位置及城市偏移，选择的问题可以不同。变化时刻和正确地址都只用于模拟反馈和评分。新实验重采样了示范人物，不能直接拿上一轮数字作配对比较。

- 按频率分配给八个高频别名各三次，另外八个各一次。
- 平均分配给每个别名两次。以上两种策略每轮使用随机打乱的人物。
- 优先追问先核验一轮，再追问不确定的别名，优先选没有保留记录的人物。
- 主动选例沿用优先追问，额外挑选预期能提供更多信息的人物。

### 同时变化

第 17 轮开始，八个别名改变含义。以下为变化组的正确 / 错误 / 拒答次数，每格共 160 次。最后一列是本机一轮的耗时中位数。

| 策略 | 变化后第一轮 | 第二轮 | 第四轮 | 毫秒 / 轮 |
|---|---:|---:|---:|---:|
| 按频率分配 | 1 / 91 / 68 | 39 / 35 / 86 | 74 / 16 / 70 | 5.20 |
| 平均分配 | 0 / 78 / 82 | 10 / 18 / 132 | 105 / 1 / 54 | 5.04 |
| 优先追问 | 33 / 112 / 15 | 93 / 53 / 14 | 156 / 3 / 1 | 8.67 |
| 主动选例 | 45 / 100 / 15 | 119 / 22 / 19 | 160 / 0 / 0 | 22.88 |

第四轮主动选例给变化组分配 414 次反馈，稳定组 226 次，共 640 次。稳定组当轮答对 160/160，最后一轮为 159/160。按频率分配时两组各 320 次反馈。主动策略首轮错得更多，对误答代价高的场景不能只看第四轮满分。若已有别名尚未表现出冲突，模型可能仍然很确信旧地址。

### 分散变化与全稳定对照

随机选择八个别名，各自在第 11 至 23 轮内独立改变一次。按每个别名自身改变的时间对齐，主动选例在变化后的第一轮答对 134/160，错 19 次，拒答 7 次。第四轮答对 160/160，平均分配答对 109/160。改变分散时，一轮中同时争取反馈的别名更少。若全程无变化，第 32 轮主动选例答对 320/320，平均分配答对 315/320，另 5 次拒答。

本轮测试只涵盖合成的别名映射和已知人物事实，不涉及语言模型重新训练。策略需要能主动获得问题的反馈，纯被动输入无法直接使用。不同轮次复用相同历史。计时对同时变化场景的前五个种子重跑 160 轮，包含选题、模拟反馈和记忆更新，不含初始化、最终评测、网络与人工等待。

## 接口与复现

在 仓库根目录使用 Python 标准库。requests 是逐问生成器，不向外发送消息。调用者先提供填好事实的 NoisyMemory、待核验的别名和候选人物。传入随机打乱的名单可减少同分时的位置偏好。下例用已知 studio 记录模拟人工回答。

```python
from taijiflow.retrieval.memory.active_budget import requests
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory

m = NoisyMemory(['Bern','Paris','Oslo','Rome'], feedback_bytes=4352, policy='adaptive')
people = ['Iris','Hugo','Mira','Nina']
for name in people:
    m.add(f"{name}'s studio is in Bern.")
    m.add(f"{name}'s workshop is in Paris.")
for alias, name, question in requests(m, ['atelier'], people, 4):
    m.teach(question, m.data[name,'studio'])
assert m.ask("Where is Mira's atelier?") == 'Bern'
```

每次拿到问题后先调用 teach，再获取下一题。轮内只更新反馈，人物事实变化时重新启动一轮。无人有可用记录时生成器直接结束。若预算小于别名数，只核验名单前部。使用 select_person=False 可切换为优先追问。

```bash
uv run --locked tools/run.py retrieval active_check
uv run --locked tools/run.py retrieval active_eval
uv run --locked tools/run.py retrieval active_cost
```

[算法](../../src/taijiflow/retrieval/memory/active_budget.py) · [逐轮汇总](../../results/retrieval/active_summary.csv) · [分种子结果](../../results/retrieval/active_runs.csv.gz) · [计时](../../results/retrieval/active_cost.csv)
