# 连续微调后，原有语言能力还剩多少？

**当前建议**　能回放旧文本、能保留两套权重时，优先试 dual。若需要逐本撤回增量、降低较早新任务的退化，使用 mixture。能准确识别来源时可直接选用相应增量。两种自动混合都可绕过扩展恢复原始模型。原始 BPC 接近不意味着每条输出都相同。

## 实验

固定 [上一轮](README.md) 的 TaijiFlow 分位置模型和 Mamba 风格模型各一份权重（种子 0）。原始测试是未用于基座训练的莎士比亚文本。新文本来自 [NLTK Gutenberg 语料](https://www.nltk.org/book/ch02.html) 的《爱丽丝漫游奇境记》《爱玛》《白鲸》。各取前 100000 个字符学习，末尾 16384 个字符测试，中间隔开。统一原有 65 字符表，无法表示的字符替换为空格。未开启上轮后缀缓存。

三种循环顺序 ABC、BCA、CAB，训练采样与增量初始化也随轮次变化。每个主干、每种顺序执行全量、回放、共享低秩、独立低秩四条训练路线。每本 200 步，每步 16 个 48 字符窗口，优化器逐本重置。全量学习率 0.002，低秩 0.01。训练总字符数相同，回放只用 12 个窗口学习新书，另外 4 个从莎士比亚和此前新书的训练区轮流取样。回放需要保留或重新访问原训练数据。各低秩模块只改前馈两层与输出层，秩为 4，初始残差为零。每本独立模块新增 TaijiFlow 3492、Mamba 2836 个参数。共享模块训练三轮，独立模块各自从相同基座出发。

按每轮结束后的测试结果计算 BPC，越低越好。新书均值为全部学完后对三本书等权平均。前两本遗忘是某本书最后的 BPC 减去从学完该书到最后的最低 BPC，再对前两本和三种顺序平均。它衡量相对最佳时刻的退化，绝对表现要结合新书均值判断。交替测试将四段测试文本每 16 块（768 字符）切换一次，循环 21 次，不给切换信号。主干状态每 48 字符重置。空白项未测。

### TaijiFlow

|方法|原始 BPC|三本新书|前两本遗忘|交替文本|
|---|---:|---:|---:|---:|
|未更新|2.8739|3.2459|—|3.1349|
|全量连续训练|3.3145|2.8827|0.2252|—|
|25% 回放|3.0622|2.8107|0.0782|2.8684|
|共享低秩模块|3.2268|3.0194|0.1973|—|
|独立模块，给定来源|2.8739|2.8984|0|2.8720|
|独立模块，按前文硬选择|2.8758|2.9109|0.0069|2.9232|
|独立模块，字符二元统计选择|2.9828|2.9154|—|2.9537|
|mixture，基座与三套独立模块|2.8733|2.9000|0.0015|2.9084|
|dual，基座与回放模型|2.8669|2.8099|0.0766|2.8244|

### Mamba 风格对照

|方法|原始 BPC|三本新书|前两本遗忘|交替文本|
|---|---:|---:|---:|---:|
|未更新|2.7563|3.1528|—|3.0244|
|全量连续训练|3.2928|2.7581|0.2649|—|
|25% 回放|2.9738|2.6751|0.1043|2.7379|
|mixture|2.7544|2.7968|0.0013|2.7912|
|dual|2.7479|2.6746|0.1031|2.6853|

两种主干趋势一致。Mamba 风格版本在绝对预测误差上更低。dual 是观察前几轮结果后追加的探索性方案。仅测试同语言小说与戏剧、两个小型检查点和三种顺序，没有证明大模型通用技能保持。各方法的存储、可访问历史、学习率和推理计算量不同。

## 无标签切换

每个模型按最近四个完整块（最多 192 个字符）的已观察后继对数概率之和打分。当前块的权重为 softmax(分数 / 4)，对各模型的预测概率做加权平均。首块等权。允许使用刚读入的当前块首字符作为上一块最后一个已知答案。不会读取当前要预测的字符。自动硬选择用得分最高者，平分选基座。二元统计版本用每个来源训练区前 10 万字符估计转移概率，便于仅运行一个主干，但保留原始能力较差。

默认 dual 保存并运行两套完整模型。默认 mixture 计算四路预测，三个低秩模块与原模型共享冻结权重。两种模式均可开启[单路径快速推理](FAST.md)，每块只运行一个候选模型。自动选择可能误选，需要原始输出时用 base。

## 运行

在仓库根目录使用 [PyTorch 环境](README.md)。附带 ABC 顺序的六份低秩增量、两份回放权重和原始检查点。演示读取已有英文提示，输出每块的权重和后继字符概率，无需下载书籍。

```bash
uv run --locked tools/run.py lm adapt_demo --kind pair --mode dual
uv run --locked tools/run.py lm adapt_demo --kind mamba --mode mixture
uv run --locked tools/run.py lm adapt_demo --kind pair --mode base
uv run --locked tools/run.py lm check_continual
```

重训需要 Tiny Shakespeare 和 NLTK 文本包，两者均校验摘要。依次运行以下命令，结果写入当前目录。训练输出按顺序编号到 continual_runs，演示固定使用 adapters 下的已发布版本。

```bash
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/taiji_shakespeare.txt
curl -fsSL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip -o /tmp/nltk.zip
for i in 0 1 2; do uv run --locked tools/run.py lm continual_lm /tmp/taiji_shakespeare.txt /tmp/nltk.zip --run "$i"; done
uv run --locked tools/run.py lm book_router /tmp/taiji_shakespeare.txt /tmp/nltk.zip
uv run --locked tools/run.py lm continual_report
```

[逐轮结果](../../results/lm/continual_stages.csv) · [自动路由与交替测试](../../results/lm/book_routes.csv) · [对照汇总](../../results/lm/continual_results.csv) · [训练实现](../../src/taijiflow/lm/continual/continual_lm.py)
