# 百万参数实验与卷积采样间隔

沿用[上一轮扩展实验](LARGER.md)的 Tiny Shakespeare 训练协议。宽度从 96 增至 192，每层的混合器与前馈层合计预算从 88000 增至 352000。三层，Transformer 使用四头。每次 1000 步，每批两段 1024 字符，共 204.8 万个训练目标。种子 0、1、2 对应相同的训练位置和学习率日程。未按模型单独调参或配平计算量。单线程 CPU FP32，十二次训练并发，训练秒数受并发负载影响。

| 名称 | 参数 | 各层混合器 | 直接感受野 |
|---|---:|---|---:|
| transformer | 1083956 | 三层因果自注意力 | 1024 |
| wide | 1083359 | 三层八点门控卷积 | 22 |
| short_wide | 1083357 | 首层 16 步指数响应加局部卷积，后两层八点卷积 | 30 |
| dilated | 1083357 | 与 short_wide 权重初始化相同，后两层采样间隔改为 2 和 4 | 58 |

新方案用因果左填充，感受野为 16 + 7×2 + 7×4。梯度检查覆盖全部 58 个字符。保留单一交叉熵。指数响应是连续时间衰减的有限截断，不涉及生成式流匹配。

## 评测协议

同域测试为 55296 个目标。跨作品均取末尾 61441 个规范化字符，预测 61440 次。沿用[跨语料协议](TRANSFER.md)的哈希校验、字符表和未登录字符替换。复测组为 Bryant、Chesterton、Milton。新增组为 Burgess、Edgeworth、Whitman。模型冻结，外部历史仅从当前文本已出现的字符构建。只用莎士比亚验证集选择 1024 历史强度，并沿用到 3072。神经网络仍按 1024 重置。各组等权平均作品与种子，BPC 越低越好。每组只含三个训练种子，作品与种子组合共享权重或语料。

计时在全部训练和质量评测结束后串行进行。复用上轮单线程 CPU 整块前向协议，包含 softmax，开启历史时包括 1024 后缀索引与融合，未测 3072 耗时。指数响应已折叠。轮换模型顺序，每次 8192 字符，预热后取六轮中位数再跨种子平均。没有测 GPU 或逐字符生成。

## 复现

在仓库根目录准备 DATA、ARCHIVE，分别指向 Tiny Shakespeare 和 NLTK Gutenberg 压缩包。以下串行示例将权重写入单独目录。

```bash
for seed in 0 1 2; do
  for kind in transformer wide short_wide dilated; do
    uv run --locked tools/run.py lm million "$DATA" million_runs "$kind" "$seed"
  done
done
uv run --locked tools/run.py lm million_check
uv run --locked tools/run.py lm million_eval "$DATA" "$ARCHIVE" million_runs
uv run --locked tools/run.py lm million_eval "$DATA" "$ARCHIVE" million_runs --combine
uv run --locked tools/run.py lm million_report
```

## 结果

下表为测试 BPC，三种设置依次是无历史、外部历史 1024 和 3072。推理耗时单独列出，仅对应 1024 历史，每 1024 字符的毫秒数。

|模型|莎士比亚|三部复测作品|三部新增作品|推理 ms|
|---|---|---|---|---:|
|transformer|2.5553 / 2.3951 / 2.3462|2.8793 / 2.7425 / 2.6770|3.0351 / 2.8310 / 2.7296|36.21|
|wide|2.3511 / 2.2056 / 2.1535|2.7236 / 2.6008 / 2.5376|2.9201 / 2.7331 / 2.6334|22.99|
|short_wide|2.3425 / 2.2047 / 2.1555|2.7302 / 2.6060 / 2.5413|2.9256 / 2.7369 / 2.6357|22.85|
|dilated|2.4085 / 2.2573 / 2.2008|2.8180 / 2.6847 / 2.6129|3.0135 / 2.8154 / 2.7062|22.92|

纯局部模型加 3072 外部历史在三组平均值上领先，新增组三个种子平均 BPC 的样本标准差为 0.00524，Transformer 为 0.00281。对比上轮相同作品、相同协议，纯局部模型复测组从 2.58607 降至 2.53762。扩大采样间隔在六本书与三个种子的 18 个配对中均落后于原分层版本，无历史和 3072 历史下都如此。保持原默认配置。训练并发时 Transformer 三次用时为 229 至 327 秒，受系统负载影响，不将训练计时作为稳定加速比。

[逐作品与种子数据](../../results/lm/million_results.csv) · [时间与参数](../../results/lm/million_times.csv) · [汇总脚本](../../tools/lm/reports/million_report.py)
