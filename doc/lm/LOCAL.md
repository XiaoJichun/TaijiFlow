# 局部特征与双位置记忆

在 Tiny Shakespeare 字符预测上，建议将 `wide_localpair` 用作保留双位置记忆的实验主干。若仅关注这份语料的短程预测，`wide` 更简单，均值更低。旧的持续学习模块仍与原基座配套，新主干尚未验证多轮微调后的遗忘。

## 改了什么

原版 pair 先做逐通道因果卷积，再将卷积特征送入差量记忆。混合器输出依赖查询读出的结果。新增 localpair 先把输入投影成内容和输出门，卷积后的内容同时作为记忆写入值和直接输出的局部特征。读出和局部特征相加，再通过输出门。训练仍只优化下一字符交叉熵。

```text
(v, g) = Linear(x)
u = SiLU(CausalDepthwiseConv(v))
r = DeltaScan(q(u), k(u), u, sigmoid(beta(u)))
y = Linear((u + r) * SiLU(g))
```

- localpair 对当前和前一位置分别归一化再拼接成地址。localdelta 使用单位置地址。local 去掉读写分支，三者都用 48 个通道、长度 4 的卷积。
- wide 使用两层 96 通道、长度 8 的局部卷积，关闭外部缓存后感受野最多 15 个字符。
- wide_localpair 第一层用 wide，第二层用 localpair。第二层可以读取当前 48 字符块内更早的位置。每个块重新初始化状态。

各版本相应调整前馈层宽度以接近相同参数量。wide 同时改变了宽度和卷积核长度，实验无法区分两项各自的贡献。

## 结果

复用[原实验](README.md)的 Transformer、Mamba 风格和 pair 权重，训练 15 个新模型，统一重新评分。每种配置使用种子 0、1、2，各训练 1000 步，批量 16，块长 48，共 768000 个训练字符。按相同种子采样相同训练块。未使用外部缓存、路由器或增量模块。BPC 为三次测试均值和样本标准差，困惑度按均值计算。

| 主干 | 参数 | 验证 BPC | 测试 BPC ↓ | 困惑度 | 毫秒 / 块 ↓ |
|---|---:|---:|---:|---:|---:|
| Transformer | 50723 | 2.8314 | 2.8880 ± 0.0139 | 7.403 | 0.393 |
| Mamba 风格 | 50811 | 2.6889 | 2.7714 ± 0.0154 | 6.828 | 1.251 |
| pair | 50785 | 2.8261 | 2.8803 ± 0.0071 | 7.363 | 0.914 |
| local | 50867 | 2.7282 | 2.7992 ± 0.0316 | 6.961 | 0.431 |
| localpair | 50739 | 2.7446 | 2.8060 ± 0.0063 | 6.994 | 0.939 |
| localdelta | 50739 | 2.7364 | 2.7997 ± 0.0157 | 6.963 | 0.742 |
| wide | 50807 | 2.6872 | 2.7614 ± 0.0163 | 6.781 | 0.435 |
| wide_localpair | 50773 | 2.7114 | 2.7734 ± 0.0055 | 6.837 | 0.724 |

单线程 CPU，批量 1，种子 0，测试集前 64 块，预热一次后轮换模型顺序测八轮取中位数。仅测主干前向。Transformer 使用 PyTorch 的缩放点积注意力，Mamba 风格使用未融合循环。延迟只代表本机实现，不能外推到 GPU、逐字符生成或其他上下文长度。

混合版三个种子的测试 BPC 均低于 pair 和 Transformer，较 pair 的困惑度下降约 7.1%。与 Mamba 风格的均值相差 0.0020 BPC。纯局部版在三个种子上都低于混合版，且速度更快。当前结果支持改善局部建模，尚不能证明双位置记忆在此任务上有额外收益。测试集已用于多轮探索，三次训练的细小差距仍需独立语料验证。

## 复现

在仓库根目录使用原实验的语料。前两行可直接运行发布的种子 0 权重。

```bash
uv run --locked tools/run.py lm demo --model wide_localpair --no-cache
uv run --locked tools/run.py lm demo --model wide --no-cache
uv run --locked tools/run.py lm check
uv run --locked tools/run.py lm train /tmp/taiji_shakespeare.txt --models transformer mamba pair local localpair localdelta wide wide_localpair
uv run --locked tools/run.py lm local_eval /tmp/taiji_shakespeare.txt
```

[模型](../../src/taijiflow/lm/models/backbones.py) · [逐次评分](../../results/lm/local_runs.csv) · [汇总](../../results/lm/local_summary.csv) · [评测代码](../../tools/lm/evaluation/local_eval.py)
