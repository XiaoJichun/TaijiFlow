# TaijiFlow

TaijiFlow 研究分层序列建模、在线记忆和低干扰持续学习。代码覆盖基础算子、结构化检索和字符语言模型。最新实验在相同的 Bounded28 表上比较连续读取与四组读取，详见[实验报告](doc/lm/SMOOTH.md)。

## 快速开始

在仓库根目录运行。使用 uv 管理 Python 环境和全部依赖，默认使用 Python 3.10 和 PyTorch 2.6 CPU 版。随附的小模型可直接演示。

```sh
uv sync --locked
uv run --locked tools/run.py core verify
uv run --locked tools/run.py retrieval demo
uv run --locked tools/run.py lm demo --model wide_localpair --stream --recall short --count 80
uv run --locked tools/check.py
```

查看某一领域的可运行命令时可以省略最后的模块名，例如 `uv run --locked tools/run.py lm`。运行单个检查可用 `uv run --locked tools/run.py lm smooth_check`。各工具的相对路径以 `results/<领域>` 为基准，外部语料和权重建议传入绝对路径。部分历史训练和评估工具会重写同名结果或示例权重。用 smooth_eval 或 error_eval 试跑时，可以传入 `--output local/trial.csv`，输出到 Git 忽略的子目录。

## 修改参数

默认参数集中在 [src/config](src/config)。单次实验可以复制[示例](src/config/example.yaml)，只写需要修改的字段。详见[配置说明](doc/CONFIG.md)。

```sh
uv run --locked python -m taijiflow.config --config src/config/example.yaml --section training
uv run --locked tools/run.py --config src/config/example.yaml lm train /tmp/taiji_shakespeare.txt
```

## 目录导航

|位置|内容|
|---|---|
|[src/config](src/config)|模型、训练、记忆、持续学习、检索与实验参数|
|[src/taijiflow/core](src/taijiflow/core)|分层变换、约束更新、组合与持续学习的标准库参考实现|
|[src/taijiflow/retrieval](src/taijiflow/retrieval)|结构化检索模型、路由、知识修订和主动学习|
|[src/taijiflow/lm](src/taijiflow/lm)|语言模型、训练、在线记忆、持续学习和共享评估逻辑|
|[src/taijiflow/assets](src/taijiflow/assets)|随包安装的示例权重、适配器与校准参数|
|[tools](tools)|统一入口、批量检查、评估、性能分析、演示及报告生成|
|[tests](tests)|按语言模型和结构化检索分类的检查脚本|
|[doc](doc)|研究历史、设计说明、各实验方法与结论|
|[results](results)|按领域归档的 CSV 明细和压缩记录|

[模块与复现指南](doc/README.md) · [算法设计](doc/DESIGN.md) · [完整研究记录](doc/overview.md) · [语言模型实验](doc/lm/README.md) · [结构化检索实验](doc/retrieval/README.md)
