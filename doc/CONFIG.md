# TaijiFlow 参数配置

在仓库根目录执行 `uv sync --locked`。修改全项目默认值时，直接编辑对应文件。单次实验建议复制 [example.yaml](../src/config/example.yaml) 为 `src/config/local.yaml`，以免改动基线。Git 忽略该目录下的 `local*.yaml` 和 `local*.yml`。

| 默认文件 | 调整内容 |
|---|---|
| [model.yaml](../src/config/model.yaml) | 模型宽度、注意力头数、上下文、局部分支、状态空间模型 |
| [training.yaml](../src/config/training.yaml) | 训练模型和种子、语料划分、学习率、梯度裁剪、训练步数、批大小、预热 |
| [memory.yaml](../src/config/memory.yaml) | 记忆表字节数、保护状态、反馈半衰期、重置周期、校准 |
| [continual.yaml](../src/config/continual.yaml) | 适配器、回放、路由、参数合并 |
| [retrieval.yaml](../src/config/retrieval.yaml) | 检索训练、噪声、知识修改与评估 |
| [experiment.yaml](../src/config/experiment.yaml) | 对照模型、评估种子、并发、输出目录、演示 |
| [recall.yaml](../src/config/recall.yaml) | 长距离召回的预填充、间距与采样 |
| [core.yaml](../src/config/core.yaml) | 基础算法与参考实验 |

## 运行一次独立实验

覆盖文件以默认文件名去掉扩展名作为顶层键。嵌套字段按键合并，列表整体替换。下面的覆盖只训练一个种子，结果写入 `results/lm/local/trial`。

```yaml
training:
  models: [transformer]
  seeds: [7]
  lr: 0.001
  small:
    steps: 100
    batch_size: 8
    warmup: 5
experiment:
  folders:
    training: local/trial
```

保存为 `src/config/local.yaml`，把语料路径换成本机已有的文本文件。

```sh
uv run --locked python -m taijiflow.config --config src/config/local.yaml
uv run --locked tools/run.py --config src/config/local.yaml lm train /tmp/taiji_shakespeare.txt
```

查看单组参数时加 `--section model` 或 `--section training`。查看命令显示合并后的 YAML。具体任务支持的命令行选项仍可覆盖这些值，例如在训练命令末尾加 `--steps 1`。

## 加载规则与复现

- `--config` 放在领域名之前，路径相对于启动目录。未指定时读取环境变量 `TAIJIFLOW_CONFIG`。两者均未设置时使用八份默认文件。直接导入库时请在导入前设置环境变量，建议用绝对路径。
- 每个进程启动时加载一次。修改后重新启动。Python 代码可通过 `from taijiflow.config import cfg` 访问 `cfg.training.small.steps` 等字段。
- 覆盖文件的未知键、错误类型、重复键以及部分越界组合会在加载时报错。记忆表至少 16384 字节且为 4 的倍数。改动模型宽度、层数后应重新训练匹配的权重，并使用独立输出目录。
- 回归测试、历史对照实验的固定取值、编码格式常量和训练得到的权重单独保留。复现已发表在仓库中的结果时，请使用原始默认配置和对应的权重。
