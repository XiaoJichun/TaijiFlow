# 连续概率读取

## 结论

在冻结的百万参数模型上，连续读取降低了两个主干在七份文本、三个种子上的全部 42 项配对 BPC。实验沿用 [Bounded28](HORIZON.md) 的 16 KiB 记忆表、9360 条容量和确认规则。表外的反馈缓存和校准系数另计。原接口默认值保持不变。

|主干与读取|Tiny Shakespeare|六部作品均值|
|---|---:|---:|
|TaijiFlow wide 四组|2.197984|2.651147|
|TaijiFlow wide 连续|2.156645|2.588765|
|Transformer 四组|2.370936|2.751363|
|Transformer 连续|2.329729|2.689292|

[逐项结果和系数](../../results/lm/smooth_results.csv) 中 gated 为[上一轮四组读取](ERROR.md)，smooth 为连续读取。BPC 越低越好。wide 两项分别降低 1.88% 和 2.35%。两种主干都从读取策略中获益。三种子共享语料，同一模型用于多本书，42 项结果有相关性。已有语料反复用于比较，尚需独立数据验证。

## 方法

四组读取按主干对候选字符的预测概率是否低于 1/32 分组。连续读取保留确认标记，为未确认与已确认各拟合一个截距和一个斜率，同样共四个参数。候选字符的原始主干概率记作 p，确认状态记作 c。加到该字符 logit 上的增量为

```text
gain = max(0, offset[c] - slope[c] × ln(max(p, 1e-12)))
```

未命中时不加分。校准只使用 Shakespeare 验证集。在慢反馈校正后的分布上，仅有一个候选字符的 logit 发生变化，因此可把拟合目标化为该字符相对其余字符的二分类交叉熵。拟合阶段使用未截断的线性增量，预测阶段截断负值。连续函数只调整读取权重，未训练 Flow Matching 模型。

主干每 1024 字符重置，慢反馈每 4096 字符重置，记忆表每 32768 字符重置。原作测试 53248 个目标，六部作品各 61440 个目标。按种子与作品等权平均。单线程 CPU 上用 wide 种子 0 的前 4096 个测试字符，预热后轮换顺序计时九轮，校正耗时中位数从四组的 53.22 增至连续的 54.59 微秒每字符，约增加 2.6%。不含主干推理。

## 复现

从仓库根目录运行。DATA 和 ARCHIVE 为语料文件绝对路径，WEIGHTS 为包含 wide 与 transformer 三个种子权重的目录绝对路径。检查点按[百万参数实验](MILLION.md)生成。仅运行 smooth_check 时可直接使用仓库中的结果，无需下载外部语料。

```sh
uv sync --locked
uv run --locked tools/run.py lm smooth_check
uv run --locked tools/run.py lm smooth_eval "$DATA" "$ARCHIVE" "$WEIGHTS"
uv run --locked tools/run.py lm error_latency "$DATA" "$WEIGHTS"
```

[连续校准实现](../../src/taijiflow/lm/memory/smooth.py) 与[流式接口](../../src/taijiflow/lm/memory/addressed.py) 共用系数。以下示例中的 row 是 CSV 中与模型和种子相符的一行。每篇文本使用新实例，按上述周期调用 reset_feedback 或重新建表。

```python
from taijiflow.lm.memory import FeedbackStream

coeff = [float(row[k]) for k in ("weak_offset", "weak_slope", "strong_offset", "strong_slope")]
stream = FeedbackStream(65, 9360, float(row["slow"]), 0.0,
                        compact="bounded28", smooth_params=coeff)
scores = stream.step(logits, token)
```
