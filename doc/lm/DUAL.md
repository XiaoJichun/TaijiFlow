# 不保存原文的预测误差反馈

复用 [百万参数](MILLION.md) 的 wide 与 Transformer，各三个冻结权重，关闭所有原文后缀缓存。新增的是输出层状态，主干仍每 1024 字符重置。每 4096 字符清空一次反馈状态时，它能跨越四个主干块。未测试 4096 位自注意力或语义检索。

读到字符 x[t] 时，计算误差 e[t] = onehot(x[t]) − softmax(z[t−1])，其中 z 是未修正的主干 logits。块首误差置零。按半衰期 H 更新 s[t] = d s[t−1] + (1−d)e[t]，d = 2^(−1/H)。用 z[t] + g s[t] 预测下一个字符。它追踪模型近期对各字符的系统性高估或低估。单慢通路 H=512，逐字符推理只需上一时刻概率和一个状态，共 2×65 个 FP32 数值，即每条流 520 字节，不含主干和临时计算。双通路增加 H=32 的快状态。主干换块时保留反馈，文档切换时重置。

## 对照

第一轮额外训练线性偏置和依赖隐藏层的双门控，等参数比较即时、快、慢和双通路。每个头从相同零初始化出发，使用 200 批、每批 2×1024 个莎士比亚训练目标。4096 反馈窗口的跨作品 BPC，wide 双通路 2.82917，原模型 2.82185。看到此结果后追加简化实验，删除偏置和门控，直接在莎士比亚验证集用 LBFGS 校准一或两个标量，固定后应用到两种窗口及所有测试作品。没有重新训练主干。简化实验是探索性分析，未使用新的独立留出集。

每行以三种子和相同字符位置计算，莎士比亚 53248 个目标，六部迁移作品各 61440 个目标。跨作品等权。表中为 BPC，越低越好。

|模型与测试域|无反馈|慢 1024 窗口|慢 4096 窗口|双通路 4096 窗口|
|---|---:|---:|---:|---:|
|wide 原作|2.346077|2.342197|2.340318|2.340219|
|wide 跨作品|2.821852|2.808244|2.802950|2.803012|
|Transformer 原作|2.549854|2.544779|2.542583|2.542552|
|Transformer 跨作品|2.957195|2.934730|2.926503|2.926516|

慢通路在两种主干各自 18 个跨作品配对中均降低 BPC。两者都可使用这一修正。双通路跨作品平均没有进一步收益。未评测生成速度，不替换原默认方案。

## 复现与使用

使用相同权重时，从[标量明细](../../results/lm/scalar_results.csv)中按 model、seed 和 mode=slow 读取 slow_gain。创建 ScalarFeedback(slow_gain=该值)，每步调用 step(base,token,cache)，返回修正 logits 和新缓存。base 是当前字符对应的主干输出。初始 cache 为 None。另见[门控结果](../../results/lm/dual_results.csv)。

```bash
for k in wide transformer; do
  for s in 0 1 2; do
    uv run --locked tools/run.py lm dual_state "$DATA" million_runs dual_runs "$k" "$s"
  done
done
uv run --locked tools/run.py lm dual_eval "$DATA" "$ARCHIVE" million_runs dual_runs
uv run --locked tools/run.py lm scalar_eval "$DATA" "$ARCHIVE" million_runs
uv run --locked tools/run.py lm dual_check
uv run --locked tools/run.py lm dual_report
```
