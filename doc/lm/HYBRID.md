# 两条记录共享一个保护状态

hybrid 每桶 27 位。每条记录编码为 1 + 65 × 商 + 后继，0 留空，商最大 56。两条记录按 3706 进制打包，另有 9 种保护状态，3706² × 9 小于 2²⁷。桶号和商可以还原完整键。16 KiB 表载荷容纳 4854 桶共 9708 条，另计 520 字节慢状态、控制字段和运行时开销。

同键同值再次写入时抢占桶内唯一保护权。新键碰撞时优先保留受保护记录，最多扛过 8 次碰撞。改写撤销该键确认。相较 renew，容量和保护期限都改变了，不能把收益单独归因于压缩。

## 配对检索

[四个新种子的计数](../../results/lm/hybrid_recall.csv)。沿用 [dense](DENSE.md) 的无标记生成器和 16384 字符预填，种子 505、606、707、808。每格 2048 题，每对数字为一次写入 / 提前 128 字符同值写入后再次确认的命中百分比。改写组提前写入不同旧值，结果逐格等于单次组。所有失败均为未命中。各组共用底样，未调用模型。

|间隔|renew|dense11|dense12|hybrid|
|---:|---:|---:|---:|---:|
|128|99.90 / 100|99.27 / 99.27|100 / 100|100 / 100|
|1024|97.36 / 100|91.55 / 91.55|98.34 / 98.34|98.54 / 100|
|4096|73.14 / 99.95|73.24 / 73.24|83.20 / 83.20|79.59 / 100|
|16384|8.84 / 95.07|27.29 / 27.29|20.85 / 20.85|16.06 / 99.22|

另用 [credit](CREDIT.md) 带标记的繁忙预填，间隔 16384，512 题。单次 / 重复命中数为 renew 29 / 481，dense12 106 / 106，hybrid 58 / 501。这里的单次与重复保持同一段繁忙前缀，仅替换四个字符。

## 冻结主干的文本复测

[新结果](../../results/lm/hybrid_results.csv) 与 [已有对照](../../results/lm/renew_results.csv) 的 split 列，按确认状态分别使用验证集校准的增益。每行三个种子，跨作品再对六本书等权平均。每 4096 字符重置，BPC 越低越好。

|主干与表|Tiny Shakespeare|跨作品|
|---|---:|---:|
|TaijiFlow wide + renew|2.279910|2.743059|
|TaijiFlow wide + hybrid|2.280092|2.743742|
|Transformer + renew|2.458416|2.849300|
|Transformer + hybrid|2.458984|2.850522|

两个主干使用同一新表时 wide 的平均 BPC 较低，旧表也有相近差距。新表没有改善文本均值。CPU Python 随机流单步中位耗时 renew 1.47、dense12 1.43、hybrid 2.65 微秒，含表初始化摊销，不含模型。保留原默认，仅在长距离重复检索优先时考虑 hybrid。

## 复现

在仓库根目录下使用已有百万参数检查点与语料。流式接口指定 compact='hybrid' 和容量 9708。

```sh
uv run --locked tools/run.py lm credit_check
uv run --locked tools/run.py lm hybrid_check
uv run --locked tools/run.py lm hybrid_recall
uv run --locked tools/run.py lm hybrid_busy
uv run --locked tools/run.py lm credit_eval /tmp/taiji_shakespeare.txt /tmp/nltk.zip /tmp/tf_million --workers 6 --mode hybrid
```

## 流式读写优化复测

前文耗时为初版数据。流式预测在下一字符到达时更新刚查询的键。新版缓存最近一次解码结果，命中时跳过重复寻址和解码，用 Struct 原地访问五字节窗口。每次写入都使缓存失效，避免相邻桶重叠时旧数据覆盖新值。16 KiB 表外每流新增一个最多含八个整数的元组，调用方应通过 put 或 step 更新，避免直接修改 entries。

[同轮对照](../../results/lm/hybrid_speed.csv) 在 CPU 上对每类前 4096 字符连续运行 8 遍，每遍重置，9 轮随机排列实现顺序，报告中位微秒数。含初始化、step 和 confirmed，不含模型。

|输入|初版 Hybrid|优化后 Hybrid|Renew|Hybrid 耗时降幅|
|---|---:|---:|---:|---:|
|随机|2.590|1.952|1.574|24.6%|
|周期 17|2.507|1.878|1.697|25.1%|
|Shakespeare|2.600|1.948|1.684|25.1%|

在仓库根目录执行 `uv run --locked tools/run.py lm hybrid_speed /tmp/taiji_shakespeare.txt` 可复测。逐字符核对 1,377,553 步的预测和确认标志，每 1024 步及末尾比较表内容，另测 10000 组相邻桶交错写入。全部通过。独立目录复跑 hybrid_recall 和 credit_eval，192 行合成结果和 42 行文本结果分别与原 CSV 逐字节一致。credit_check 和 hybrid_check 也通过。

## 长间隔分组淘汰实验

可选模式 `compact='lanes'`，容量仍为 9708。仅当双槽已满、都未受保护且写入新键时，按键商的奇偶性分组。尽量各保留一条，无法区分时淘汰旧记录。连续同组写入可能长期保留另一组的旧记录，代价是更早丢失本组近期记录。确认和同键改写优先于分组。

[配对结果](../../results/lm/lanes_recall.csv) 使用新种子 909、1010、1111、1212，每行每策略 2048 题。各列为单次 / 重复命中数，改写组与单次组逐格相同，无错误值返回。gained 和 lost 分别为相对 Hybrid 多找回和少找回的题数。与上表种子不同。

|间隔|Hybrid|Lanes|Dense11|Dense12|
|---:|---:|---:|---:|---:|
|128|2048 / 2048|2025 / 2048|2021 / 2021|2048 / 2048|
|1024|2007 / 2048|1889 / 2048|1909 / 1909|2020 / 2020|
|4096|1635 / 2048|1434 / 2044|1473 / 1473|1690 / 1690|
|16384|320 / 2033|414 / 2023|565 / 565|426 / 426|
|32768|17 / 1578|80 / 1636|134 / 134|40 / 40|

间隔 16384 的单次组多找回 201 题、少找回 107 题，四个种子净增 14、17、29、34 题。带标记繁忙预填 512 题，Hybrid 58 / 501，Lanes 77 / 503。纯长间隔单次任务仍优先 Dense11。若同时需要超长间隔的重复记忆，可以试用 Lanes。

[文本复测](../../results/lm/lanes_results.csv) 沿用三个种子和 4096 字符重置，无法覆盖超长间隔。在 Shakespeare 和六部跨作品均值上，wide 的 split BPC 分别为 2.280274 和 2.743862，Transformer 为 2.459204 和 2.850697。两者都略差于 Hybrid，保持原默认配置。

复现时运行 `uv run --locked tools/run.py lm lanes_recall`、`uv run --locked tools/run.py lm hybrid_busy` 和 `uv run --locked tools/run.py lm credit_check`，文本测试使用上方 credit_eval.py 命令并改用 `--mode lanes`。
