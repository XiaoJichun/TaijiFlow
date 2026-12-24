# 根据重复确认调整记录保留时间

沿用[双槽实验](COMPACT.md)的 65 字符词表和 16 KiB 地址表。每条记录用原先空余的 3 位保存 0 至 7 的保护等级。写入同键同后继时 credit 加 3 并封顶，renew 直接置 7。首次写入或后继改变时为 0。同桶两条记录发生竞争时，保留等级较高者，平局保留最近写入者。幸存记录降一级。时间以同桶碰撞计，不按字符数计。原表载荷不变，另有 520 字节慢状态及控制字段。

## 合成检索

沿用原试验的配对随机流。预填 16384 个干扰字符，随后写入目标三字符键和后继，间隔指定数量的随机字符再查询。重复组在目标前 128 个字符处也写入一次同一键值；修订组在该处写入不同旧值。繁忙组预填同一段 2048 字符八次，让竞争记录也被确认。各组在相同预填及目标上比较，非独立重复。credit 初测后追加 renew 和繁忙组，属于探索性结果。

下表为间隔 16384 时的找回数，每格共 512 题。保留符号使目标键不会在随机干扰中出现。全部未命中均计失败。合成任务测记忆表，不调用语言模型。

|情况|单槽|原双槽|旧快慢分层|credit|renew|
|---|---:|---:|---:|---:|---:|
|一次写入|63|41|39|41|41|
|重复确认|63|41|40|234|487|
|修订后只写一次|63|41|39|41|41|
|繁忙预填，一次写入|63|41|321|29|29|
|繁忙预填，重复确认|63|41|310|160|483|

普通预填下，renew 单次写入在 128、1024、4096 的命中数为 512、500、383，双槽为 512、501、383。繁忙预填下，4096 间隔单次写入从 383 降至 315。高等级会挤占新记录，不能据重复组推断一般检索能力。模拟时仅重放查询桶内写入，抽样核对完整逐字符执行。[全部计数](../../results/lm/credit_recall.csv)

## 文本预测

同一批冻结模型和测试位置，主干 1024 字符重置，反馈每 4096 字符重置。先单独换替换策略，再对等级大于零及其余命中分别在莎士比亚验证集校准加分。下表是六部跨作品三种子平均 BPC，越低越好。

|主干|原双槽|credit 单一加分|credit 分档|renew 单一加分|renew 分档|
|---|---:|---:|---:|---:|---:|
|wide|2.748714|2.748665|2.743033|2.748686|2.743059|
|Transformer|2.854576|2.854498|2.849303|2.854523|2.849300|

文本收益主要来自分档加分。两种分档方案均在 wide 的 15/18、Transformer 的 13/18 个书与种子配对上胜过原双槽。未测延迟。优先保留反复确认的记录时可选 renew，单次记录重要时保留原策略。

选取[credit](../../results/lm/credit_results.csv)或[renew](../../results/lm/renew_results.csv)中对应模型和种子的 slow、weak_gain、strong_gain。调用 `FeedbackStream(65,8192,slow,weak_gain,compact='renew',strong_bonus=strong_gain)`，注意 compact 与参数表一致。

```bash
uv run --locked tools/run.py lm credit_check
uv run --locked tools/run.py lm credit_recall
uv run --locked tools/run.py lm credit_eval "$DATA" "$ARCHIVE" million_runs
uv run --locked tools/run.py lm credit_eval "$DATA" "$ARCHIVE" million_runs --mode renew
uv run --locked tools/run.py lm credit_report
```
