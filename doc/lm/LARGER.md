# 27.8 万参数字符模型的扩展实验

沿用 [512 字符实验](LONG.md) 的 Tiny Shakespeare 划分、字符表和稀疏历史算法。宽度从 48 增至 96，层数从 2 增至 3，Transformer 用 4 个头，训练窗口从 512 增至 1024。每次训练 1000 步、每批两段，共抽样 204.8 万字符，允许重叠。语料没有扩大。参数、窗口、训练量同时变化，不能单独归因。

三个种子各训练三种模型，共九个单线程 CPU 进程并行运行，PyTorch 2.6.0 CPU FP32。每个种子共享样本位置和 AdamW 学习率计划，未对各模型分别调参。用前馈宽度配平参数，未配平浮点计算量。wide 是三层局部卷积，short_wide 仅第一层加 16 步指数衰减响应。两者直接感受野分别为 22 和 30 个字符。衰减响应在推理前折叠到卷积核。

## 结果

同一批 55296 个测试字符，历史与主干在块边界重置。按模型、窗口和种子在验证集选择历史权重。下表每格为关闭历史 → 启用历史的平均测试 BPC，越低越好。

|模型|训练参数|512|1024|训练秒数|
|---|---:|---:|---:|---:|
|Transformer|277619|2.63817 → 2.52397|2.63213 → 2.46919|114.98|
|wide|277889|2.43308 → 2.33229|2.42864 → 2.28771|65.66|
|short_wide|277887|2.42618 → 2.32689|2.42210 → 2.28330|70.12|

1024 窗口的困惑度取 2 的平均 BPC 次方。标准差跨三个训练种子计算。推理在训练结束后串行测试，每次 8192 个字符，预热一轮后交错测量六轮，取各自中位数再跨种子平均。包含 softmax 和启用时的历史计算，不含数据加载。单位为每 1024 个字符的整块评分毫秒数。

|模型|启用历史 BPC 标准差|字符困惑度|无历史 ms|有历史 ms|
|---|---:|---:|---:|---:|
|Transformer|0.01615|5.5373|19.044|19.941|
|wide|0.00967|4.8828|8.052|9.023|
|short_wide|0.00374|4.8679|8.042|9.008|

按相同位置先取三种子的平均 BPC，启用历史后 short_wide 在 54/54 块优于 Transformer，在 33/54 块优于 wide。按整个测试集比较，它在 3/3 个种子优于 Transformer，在 2/3 个种子优于 wide。连续文本块具有相关性。相较 wide 的平均优势仅 0.00441 BPC，训练时间多约 6.8%。两种局部模型都有明显优势，无法归因于指数衰减本身。长距离重复信息由外部记忆读取。未验证新语料、逐字符生成、GPU 吞吐或通用长距离推理。

[逐次结果](../../results/lm/larger_results.csv) · [逐块结果](../../results/lm/larger_blocks.csv)

## 复现

在仓库根目录设置 DATA 为原语料路径，按可用资源选择并发度。下面按次串行训练，耗时会受负载影响。

```bash
for seed in 0 1 2; do
  for model in transformer wide short_wide; do
    uv run --locked tools/run.py lm larger_train "$DATA" larger_runs "$model" "$seed"
  done
done
uv run --locked tools/run.py lm larger_eval "$DATA" larger_runs
uv run --locked tools/run.py lm larger_report
uv run --locked tools/run.py lm check
uv run --locked tools/run.py lm long_check
```
