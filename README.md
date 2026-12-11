# Arena 测试五 · 摩尔线程 MTT S3000

在单机双 S3000 上，Arena 在独立训练回放前选中了 `PP2 [3,1]`。实测中，该布局相对手工 `TP2 [4]` 的训练吞吐提升 **27.9%**，完整训练步耗时降低 **21.8%**。

| 目录 | 内容 |
| --- | --- |
| [crius-torch/](crius-torch/) | Crius 完整源码，含 MUSA 训练适配、TP 规约建图和双阶段 1F1B 估时修正。[来源及改动](crius-torch/TEST5-SOURCE.md) |
| [Megatron-LM/](Megatron-LM/) | 配套 Megatron-LM 完整源码，含 MUSA 随机数、混合精度优化器、设备和梯度适配。[来源及改动](Megatron-LM/TEST5-SOURCE.md) |
| [platform/](platform/) | 环境配置、算子与通信采样、阶段探针、独立训练回放、源码补丁、结果和报告。 |

## 真机复测结果

| 布局 | TP/PP/DP | 预测前反向（ms） | 实测前反向（ms） | 实测完整步（ms） | 吞吐（tokens/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| TP2 `[4]` | `2/1/1` | 1,880.56 | 1,984.33 | 2,224.42 | 920.69 |
| 自动 PP2 `[3,1]` | `1/2/1` | **1,511.24** | **1,475.64** | **1,738.60** | **1,177.96** |

Arena 预测 PP2 的前反向少用 369.32 ms，实测少用 508.68 ms，`ranking_matches=true`。两候选的探针与回放均预热 2 步、计时 5 步。回放每步取两 rank 较长的耗时再对 5 步取均值。吞吐按每步 2,048 个 token 除以完整步均值计算。[控制台结果](platform/results/test5-s3000-stage-probe-v2.json) · [结题测试报告](platform/reports/摩尔线程S3000结题测试报告-v2.docx)

## 执行测试五

实测使用 x86-64 Ubuntu 20.04.6 宿主机、两张 MTT S3000 32 GiB、Ubuntu 22.04 容器、MUSA SDK 4.3.0（CC 2.1）、muDNN 3.1.0、Python 3.10、PyTorch 2.5.0 和 torch_musa 2.5.0。从已有的双卡 MUSA Docker 环境启动，容器需能访问两张卡，并已装好上述运行时、`make`、`g++`、匹配的 Python 头文件和 `pybind11`、`sentencepiece`、`psutil`。双卡通信经 Gloo 在 CPU 上中转。

工作负载为 FP16 GPT，4 层、隐藏维度 4096、32 个注意力头、词表大小 50000，使用 MockGPTDataset。序列长度 256，全局 batch size 8，每步 4 个 micro-batch，每个 2 个样本。

从仓库根目录执行。默认使用已有容器 `arena-s3000-torch`，在容器里创建本轮的源码和结果目录。

```bash
bash platform/tests/s3000/run-test5.sh
```

若容器或 SDK 路径不同，按 [配置示例](platform/config/node.env.example) 设置环境变量。已有同机、同负载的 `s3000-dual-profile.pkl` 和 `vocab-communication.json` 时，可指定二者所在的容器目录。真机复测使用的路径如下。

```bash
bash platform/tests/s3000/run-test5.sh --profile-dir \
  /opt/arena-s3000-build/workloads/arena-s3000-test5-4layer-vocab-cost.w0hYN5
```

| 输出 | 核对内容 |
| --- | --- |
| `TEST5_S3000_STAGE_PROBE_GRAPH_COUNTS` | TP2 评分图每 rank 每步前向 32 次、反向 36 次激活张量 all-reduce。阶段探针校验相同的真实规约次数。 |
| `stage-probe-prices.json` | 两候选的阶段反向耗时采样。 |
| `stage-probe-selection.json` | 独立训练回放之前保存的候选评分、选型和探针数据 SHA-256。 |
| `TEST5_S3000_LAYOUT_PASS` | 每个布局的两 rank 均执行 7 次参数更新。 |
| `stage-probe-result.json` | 比较选型与实测，记录前反向、完整步、吞吐及 `ranking_matches`。 |

表中真机结果来自 2026 年 12 月 7 日的[归档 v2 脚本](platform/history/arena-s3000-test5-stage-probe-selection-v2.sh)。本分支从实测源码包整理出三个目录，将 TP 规约规则和双阶段 1F1B 公式写入 Crius 源码，并提供同一套探针和回放流程。整理后的入口经过本地验证，仍待真机复跑。[早期实验](platform/history/) · [源码校验值](platform/results/source-sha256.json)
