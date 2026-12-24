# 事实撤回与回答生成

固定三类关系时推荐直接回答。它只依赖 Python 标准库，读取已有事实后按关系选用一句英文模板。另提供单独微调的 TaijiFlow 模型用于测试生成和复制。原始语言模型、已有事实路由权重保持不变。新增事实与撤回只修改当前会话字典。

## 快速体验

从仓库根目录运行。前两条不需要 PyTorch，第三条使用发布的回答模型。

```bash
uv run --locked tools/run.py retrieval fact_answer --direct
uv run --locked tools/run.py retrieval fact_answer --direct "Mira lives in Paris." "Mira now resides in Bern." "Mira no longer lives in Paris." "Where does Mira live?"
uv run --locked tools/run.py retrieval fact_answer
```

在第二条示例中，Paris 已被 Bern 覆盖，撤回 Paris 不会删除 Bern。如果随后输入 `Mira no longer lives in Bern.`，再问居住地会得到 `I do not know.`，不会恢复旧地址。要继续回答，需要重新提供有效值。

## 撤回规则

沿用[事实记忆](FACTS.md)的已学地址。手写规则只识别指定的整句否定形式，例如 no longer lives in、does not work in、was not born in。先将其转换为肯定句，由原路由定位人物和关系，再比较当前城市，完全一致才删除。操作可重复执行。未保存历史版本，无法区分先后两次写入同一城市的版本。没有用本轮测试证明模型可以理解复杂否定、时序或开放域事实。

对三类关系各用四个旧值和四个不同的新值组合，先更新，再分别撤回旧值或当前值。各策略从相同的初始记录开始。

| 策略 | 撤回旧值后保留新值 | 撤回当前值后拒答 |
|---|---:|---:|
| 忽略撤回 | 48/48 | 0/48 |
| 按地址直接清空 | 0/48 | 48/48 |
| 核对地址和当前值 | 48/48 | 48/48 |

## 语言模型是否有额外收益

使用 16 个人名和 16 个城市，测试名称与回答训练词表分离。每条流有 320 个问题，涵盖首次写入、修订、旧值撤回、当前值撤回、重复撤回、恢复和其他关系。三条流合计 960 题，含 288 题未知。所有方法使用同一套种子 0 事实路由，检索在这批合成数据上答对 960 题。测试句式来自之前的事实实验，已用于开发。

从同一份 wide_localpair-0 权重分别全量微调两个副本。每种方式用三个种子各训练 500 步，批量 16，交叉熵只计算回答及结束符。每个种子对应一条测试流。逐字版将检索城市和问题提供给模型，要求它自己拼出城市。复制版在输入中用一个符号表示存在已知值，模型在输出中生成该符号后，程序替换为检索到的完整城市。两种模型都使用贪心解码。以下是核对前的原始成绩，未知问题要求明确拒答。

| 方式 | 结尾城市或拒答正确 | 整句匹配 |
|---|---:|---:|
| 模型逐字拼写 | 236/960 | 236/960 |
| 模型生成句式并复制城市 | 958/960 | 918/960 |
| 按地址直接组织句子 | 960/960 | 960/960 |

逐字版拼写未见城市时全部失败，236 次正确均来自拒答。复制版仍有 40 次城市正确、句式不匹配。不能把复制机制的得分解释为模型自己记住了城市。

发布的回答模型固定为种子 0。实际接口无记录时直接拒答，有记录时将生成句与该地址的标准回答比较，若不一致只返回城市。在相同三条流上，核对后有 956 个完整标准句和 4 个城市短答，全部保留正确值或拒答。此结果单独统计，不能与多种子原始成绩相减来估计核对收益。两种接口的三类关系均已知，直接回答在本任务上更简单。

## 复现

在 仓库根目录下执行。评测会训练 6 个副本并重新写入种子 0 的复制版权重。核验脚本另外检查同名城市、不同人物、不同关系、传闻与重复撤回。

```bash
uv run --locked tools/run.py retrieval fact_check
uv run --locked tools/run.py retrieval fact_answer_eval
uv run --locked tools/run.py retrieval fact_answer_check
```

[推理接口](../../src/taijiflow/retrieval/memory/fact_answer.py) · [训练](../../tools/retrieval/training/fact_answer_train.py) · [生成结果](../../results/retrieval/fact_answer_results.csv) · [撤回对照](../../results/retrieval/fact_denials.csv) · [发布权重核验](../../results/retrieval/fact_deployed.csv)
