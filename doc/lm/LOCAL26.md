# Local26 的分组衰减实验

沿用 [Hybrid](HYBRID.md) 的双槽、完整键核验和同键修订。桶从 27 位改为 26 位，桶数 5040，容量 10080 条。末桶读写保留完整的五字节窗口，表载荷共 16384 字节，另计缓存、控制字段和慢状态。每条记录基数 3576，五种状态可装入 26 位。

重复同值后状态置 4，首次被新键挤入第二槽时降到 3。此后 Fixed26 每次新键竞争扣一级，Local26 仅在新旧键的商模 4 相同时扣一级。降至 0 后失去保护，下次新键竞争时淘汰。改写立即解除该键保护。分组来自地址，不代表语义。若持续没有同组竞争，旧记录可能一直受保护。这是离散的碰撞计数规则，未训练连续流场。

## 配对结果

[明细](../../results/lm/local26_recall.csv) 使用新种子 1313、1414、1515、1616，沿用无标记预填 16384 字符，每格 2048 题，单次 / 重复命中数。修订组逐格等于单次组，未观察到错误值。只测记忆表。不同宽度会改变键的桶分布。

|间隔|Hybrid|Lanes|Fixed26|Local26|
|---|---:|---:|---:|---:|
|128|2047 / 2048|2029 / 2046|2048 / 2048|2048 / 2048|
|1024|2021 / 2048|1863 / 2048|2016 / 2047|2016 / 2047|
|4096|1661 / 2048|1438 / 2041|1669 / 2046|1669 / 2047|
|16384|338 / 2034|457 / 2024|394 / 1596|394 / 2026|
|32768|13 / 1581|74 / 1634|30 / 492|30 / 1863|

最长间隔重复组相对 Hybrid 多找回 418 题，少找回 136 题，各种子净增 80、65、58、79 题。繁忙预填的带标记测试间隔 16384，512 题中 Hybrid 58 / 501，Lanes 77 / 503，Local26 72 / 506。优先用于超长重复检索，保持默认配置。随机 CPU 单步同轮中位数 Hybrid 1.83、Local26 1.82 微秒，差异很小。

## 文本

[Fixed26](../../results/lm/fixed26_results.csv) 与 [Local26](../../results/lm/local26_results.csv) 的 42 条 split BPC 逐条相同。每 4096 字符重置，三种子平均，六部跨作品等权。不能把相对 [Hybrid](../../results/lm/hybrid_results.csv) 的微小变化归因于分组衰减。

|主干|Shakespeare|跨作品|
|---|---:|---:|
|wide + Hybrid|2.280091|2.743742|
|wide + Local26 或 Fixed26|2.279735|2.742976|
|Transformer + Hybrid|2.458984|2.850522|
|Transformer + Local26 或 Fixed26|2.458209|2.849257|

在仓库根目录 运行，流式接口指定 compact='local26' 和容量 10080。

```sh
uv run --locked tools/run.py lm credit_check
uv run --locked tools/run.py lm hybrid_check
uv run --locked tools/run.py lm local26_recall
uv run --locked tools/run.py lm hybrid_busy
for mode in fixed26 local26; do
  uv run --locked tools/run.py lm credit_eval /tmp/taiji_shakespeare.txt /tmp/nltk.zip /tmp/tf_million --workers 6 --mode "$mode"
done
```
