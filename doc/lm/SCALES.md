# 分层缩短衰减窗口

沿用 [上一版实验](DECAY.md)。第一层 short 使用 8 个局部卷积系数和截断至 16 步的可学习指数响应，第二层 wide 只用 8 步局部卷积。两层合计能看到最近 23 个输入字符。原 decay 两层各为 48 步，在本实验能覆盖完整 48 字符窗口。关闭外部记忆，保持单一交叉熵损失。

## 探索与复测

[种子 0 至 2](../../results/lm/scale_results.csv) 中，双层衰减从 48 缩到 16 后，测试 BPC 从 2.75946 变到 2.75942。只在第一层用 48 步衰减得到 2.75019，只在第二层用得到 2.76125。看过这些结果后追加 short_wide，得到 2.75030，随后固定该组合，以新种子复测。语料划分相同，未使用新语料。

[种子 3 至 5](../../results/lm/scale_confirm.csv) 各自训练四种模型。每个种子共享 1000 批、每批 16×48 字符的训练位置。三个单线程 CPU 训练进程并行。折叠卷积后对 20 批完整窗口前向计时，取 7 轮中位数，再跨种子平均。困惑度取各次结果平均。

| 模型 | 参数 | 验证 BPC | 测试 BPC | 字符困惑度 | 训练秒 | 毫秒每批 |
|---|---:|---:|---:|---:|---:|---:|
| Transformer |50723|2.84156|2.89833|7.4568|7.90|2.206|
| 双层 decay |50803|2.68145|2.75842|6.7673|15.22|2.054|
| short_wide |50805|2.68616|2.75798|6.7646|10.02|1.893|
| 纯局部 wide |50807|2.67753|2.75121|6.7328|9.13|1.867|

short_wide 相比双层衰减训练耗时下降 34.2%，批量推理耗时下降 7.8%。测试均值相差不到 0.0005 BPC，验证均值稍差。三个复测种子上 wide 的测试 BPC 均更低。优先选 wide，需要保留衰减通路时可选 short_wide。尚未验证长文本或逐字符生成收益。

## 复现

在仓库根目录下设置 DATA 为 Tiny Shakespeare 文件路径。下列命令按种子串行运行，计时受机器负载影响。

```bash
uv run --locked tools/run.py lm train "$DATA" --models wide_decay decay_wide short wide decay short_wide --folder scale_runs
uv run --locked tools/run.py lm decay_eval "$DATA" scale_runs --scales
uv run --locked tools/run.py lm train "$DATA" --seeds 3 4 5 --models decay short_wide wide transformer --folder scale_runs
uv run --locked tools/run.py lm decay_eval "$DATA" scale_runs --confirm
uv run --locked tools/run.py lm check
```
