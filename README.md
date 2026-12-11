# Arena 测试五 · 摩尔线程 MTT S3000

测试五验证 Arena 能否选出更快的并行布局。测试使用单机双 MTT S3000，4 层 FP16 GPT，序列长度 256，全局 batch size 8，每步 4 个 micro-batch。

| 目录 | 内容 |
| --- | --- |
| [crius-torch/](crius-torch/) | 基于 `mlu_bench` 的 Crius 源码，包含 MUSA 适配、TP 规约建图和双阶段 1F1B 估时修正。[来源及改动](crius-torch/TEST5-SOURCE.md) |
| [Megatron-LM/](Megatron-LM/) | 配套的 Megatron-LM 源码，包含 MUSA 随机数、混合精度优化器、梯度及设备适配。[来源及改动](Megatron-LM/TEST5-SOURCE.md) |
| [platform/](platform/) | 摩尔主机配置、适配和测试脚本、结题报告及日志结果。 |

两套源码根据固定上游提交和已有摩尔双卡工作树重建。运行时，入口把两套源码复制到容器中新建的试验目录，并按容器的 Python ABI 编译数据集扩展。需要从上游重建或自行编写脚本时，可按源码说明提取并应用两份逐行补丁。[独立复现说明](crius-torch/TEST5-SOURCE.md)

## 执行测试五

实测使用两张 MTT S3000 32 GiB、x86-64 Ubuntu 20.04.6 宿主机、Ubuntu 22.04 容器、MUSA SDK 4.3.0（CC 2.1）、muDNN 3.1.0、Python 3.10、PyTorch 2.5.0 和 torch_musa 2.5.0。双卡通信经 Gloo 在 CPU 上中转。负载使用 MockGPTDataset，隐藏维度 4096，32 个注意力头，词表大小 50000。

从已有双卡 MUSA Docker 环境启动。容器须能访问两张卡，并已有上述运行时、`make`、`g++`、匹配的 Python 头文件、`pybind11`、`sentencepiece` 和 `psutil`。进入仓库根目录后运行以下命令，默认容器为 `arena-s3000-torch`。容器或 SDK 路径不同时，可复制并编辑 [配置示例](platform/config/node.env.example)。

```bash
bash platform/tests/s3000/run-test5.sh
```

程序采集算子和通信成本，在 `TP/PP/DP = 2/1/1 [4]` 与 `1/2/1 [3,1]` 两个候选上做阶段探测并核对 TP 规约次数。Arena 使用各阶段的实测反向耗时评分并保存选型，再分别运行两种布局。每个候选预热 2 步、计时 5 步，回放校验每个 rank 完成 7 次参数更新。

| 输出 | 核查内容 |
| --- | --- |
| `TEST5_S3000_STAGE_PROBE_LOG` | 宿主机上的完整运行日志。 |
| `TEST5_S3000_STAGE_PROBE_GRAPH_COUNTS` | TP2 每 rank 每步 32 次前向、36 次反向激活张量 all-reduce。探针校验同样的真实规约次数。 |
| `stage-probe-prices.json`、`stage-probe-selection.json` | 训练回放前的阶段探针输入、候选估时、选择及探针数据 SHA-256。 |
| `stage-probe-result.json` | 两布局独立回放的实测对比。 `ranking_matches: true` 表示选型与实测前反向最快的布局一致。 |

如果同机已有相同负载的 `s3000-dual-profile.pkl` 和 `vocab-communication.json`，可传入两份文件所在的容器目录。归档真机试验使用的是下列采样目录。

```bash
bash platform/tests/s3000/run-test5.sh --profile-dir \
  /opt/arena-s3000-build/workloads/arena-s3000-test5-4layer-vocab-cost.w0hYN5
```

## 双 MTT S3000 复跑结果

2026 年 12 月 7 日的真机实验中，Arena 在独立训练回放前选中 `pp2_auto`。这组实测使用[归档 v2 脚本](platform/history/arena-s3000-test5-stage-probe-selection-v2.sh)。源代码已经过本地重建验证，新目录入口仍待真机复跑。[源码交付快照](https://github.com/clevstute/arena-accelerator-benchmarks/tree/66bcad4cab62e1aceb6ae367f3daf34d91df3133)

| 布局 | 预测前反向（ms） | 实测前反向（ms） | 实测完整步（ms） | 吞吐（tokens/s） |
| --- | ---: | ---: | ---: | ---: |
| `tp2`，`2/1/1 [4]` | 1,880.56 | 1,984.33 | 2,224.42 | 920.69 |
| `pp2_auto`，`1/2/1 [3,1]` | **1,511.24** | **1,475.64** | **1,738.60** | **1,177.96** |

PP2 的实测前反向少用 508.68 ms，完整步耗时降低 21.8%，吞吐提升 27.9%。Arena 预测 PP2 的前反向耗时优势为 369.32 ms，实测排名与预测一致。吞吐按每步 2,048 个 token 除以完整步均值计算。[复测结果 JSON](platform/results/test5-s3000-stage-probe-v2.json) · [结题复测报告](platform/reports/摩尔线程S3000结题测试报告-v2.docx)

## 历史记录

初期实验中手工与 Arena 均使用 TP2，记录保存在[初次结题测试报告](platform/history/摩尔线程S3000初次测试报告.docx) 和 [历史试验脚本](platform/history/) 中。
