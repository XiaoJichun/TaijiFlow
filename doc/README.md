# 开发与复现指南

## 环境

仓库统一使用 uv。`.python-version` 固定默认解释器系列，`pyproject.toml` 声明依赖和 PyTorch CPU 源，`uv.lock` 记录解析结果。首次使用执行 `uv sync --locked`，无需手动激活环境。新增依赖用 `uv add`，更新项目元数据后用 `uv lock` 和 `uv sync --locked`，构建包用 `uv build --wheel`。语料和外部实验检查点不属于 Python 依赖。

## 从旧目录迁移

|原位置|新位置|
|---|---|
|根目录的五个 Python 实验|[core](../src/taijiflow/core)|
|benchmark 下的检索模块|[retrieval/models](../src/taijiflow/retrieval/models) 与 [retrieval/memory](../src/taijiflow/retrieval/memory)|
|benchmark/lm 中的模型与训练|[lm/models](../src/taijiflow/lm/models) 与 [lm/training](../src/taijiflow/lm/training)|
|语言模型的缓存、寻址、反馈和校准|[lm/memory](../src/taijiflow/lm/memory)|
|增量训练、回放和权重融合|[lm/continual](../src/taijiflow/lm/continual)|
|被多个模块复用的评估逻辑|[lm/experiments](../src/taijiflow/lm/experiments)|
|历史评测、性能、报告和演示脚本|[tools/lm](../tools/lm) 与 [tools/retrieval](../tools/retrieval)|
|实验检查|[tests/lm](../tests/lm) 与 [tests/retrieval](../tests/retrieval)|
|原 README 和设计文档|[研究记录](overview.md) 与 [设计](DESIGN.md)|

## 运行规则

从仓库根目录执行 `uv run --locked tools/run.py 领域 模块名 参数`。领域可选 core、retrieval、lm。模块名通常是原脚本去掉 .py 的文件名，原 models.py 现在为 backbones.py。旧命令 million、dual_state 分别转发到 million_train、feedback_train。入口按领域定位模块，在 results 下对应领域的目录运行。这样旧实验依赖的相对文件仍在同一个工作目录内。随包资源独立于工作目录，由 taijiflow.assets 定位。

`uv run --locked tools/check.py --workers 4` 执行不依赖外部训练检查点的离线回归和演示，可用 `--domain lm` 等选项缩小范围。需要外部语料和检查点的实验按各自报告运行。百万参数实验参考[训练说明](lm/MILLION.md)，新增连续读取参考[复现说明](lm/SMOOTH.md)。

## 项目约定

可复用的算法与数据结构放入 src，避免从包内导入 tools 或 tests。实验入口按用途放入 tools 的 evaluation、profiling、reports、demos 等目录。跨模块使用完整包路径，新增实验避免在同一领域内使用重复的文件名。训练输出和逐项指标放在 results，只有需要随包提供的小型权重放在资产目录。

## 语言模型的依赖关系

- [数据读取](../src/taijiflow/lm/data.py) 负责语料校验、字符表和切分。
- [模型层](../src/taijiflow/lm/models/layers.py) 与[检查点读取](../src/taijiflow/lm/models/checkpoints.py) 由训练和评估共用。模型和在线记忆不依赖训练入口或实验脚本。
- [批量查表](../src/taijiflow/lm/memory/batch.py) 与[逐字符读取](../src/taijiflow/lm/memory/addressed.py) 使用同一记忆布局。error29 的批量查表必须提供未校正的主干 logits，确保写入时能判断上一步预测误差。
- [校准](../src/taijiflow/lm/training/calibration.py) 在验证集拟合反馈增益，[评测指标](../src/taijiflow/lm/experiments/metrics.py) 统一计算 BPC。主干训练和反馈训练可以分别执行。

## Git 文件范围

根目录 .gitignore 统一排除虚拟环境、编辑器配置、本地密钥、语料、训练目录、临时文件和未列入示例清单的模型权重。uv.lock、.python-version、文档、随包演示资源和两个领域下第一层的 CSV 及 CSV.GZ 结果保留。个人实验请放在 results/lm/local 或 results/retrieval/local 里，避免把试跑数据写到公开结果目录第一层。

连续与分组评估可使用下列命令另存结果。相对输出路径从 results/lm 计算。所有工作进程完成后才替换目标文件，计算失败时保留原有数据。

```sh
uv run --locked tools/run.py lm smooth_eval "$DATA" "$ARCHIVE" "$WEIGHTS" --output local/smooth.csv
uv run --locked tools/run.py lm error_eval "$DATA" "$ARCHIVE" "$WEIGHTS" --output local/error.csv
```
