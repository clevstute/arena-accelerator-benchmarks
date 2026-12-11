# Arena 测试五：寒武纪 MLU580

双节点各使用一张 MLU580，通过 CNCL 跨机通信。Arena 在完整训练回放之前选中自动流水 `PP2 [3,1]`。独立回放确认该布局的前反向和完整步都更快，完整步吞吐为 TP2 的 **5.75 倍**。

| 目录 | 内容 |
| --- | --- |
| [crius-torch/](crius-torch/) | 固定版本的完整 Crius 源码，含 MLU 权重初始化、TP 规约建图和两级 1F1B 估时修正。[源码说明](crius-torch/TEST5-SOURCE.md) |
| [Megatron-LM/](Megatron-LM/) | 配套的完整 Megatron-LM 源码，含 MLU 混合精度优化器和梯度裁剪适配。[源码说明](Megatron-LM/TEST5-SOURCE.md) |
| [platform/](platform/) | 双节点配置、环境安装、离线采样、阶段探针、训练回放、结果、报告和补丁。 |

## 真机结果

| 布局 | TP/PP/DP | 预测前反向（ms） | 实测前反向（ms） | 实测完整步（ms） | 吞吐（tokens/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| TP2 `[4]` | `2/1/1` | 2,639.01 | 2,678.63 | 2,809.23 | 729.03 |
| 自动 PP2 `[3,1]` | `1/2/1` | **320.50** | **338.31** | **488.26** | **4,194.48** |

两方案每 rank 都验证了 7 次优化器更新。探针与回放各预热 2 步、计时 5 步。回放每步取两 rank 较长的时间，再对计时步取平均。吞吐按每步 2,048 个 token 除以完整步均值计算。[原始控制台结果](platform/results/test5-mlu580-stage-probe.json) · [结题测试报告](platform/reports/寒武纪MLU580结题测试报告-v2.docx)

早期 TP2 审计显示，旧图每 rank 每步只计前向 0 次、反向 16 次 FP16 激活规约，真机分别调用 32 次、36 次。新版修正规约建图和两级 1F1B 估时，并用冻结权重的阶段探针替换各级反向估时。TP2 的 FP32 词表规约另行采样。选案按预测前反向耗时排序，完整步由独立回放测得。[计数审计](platform/results/test5-mlu580-tp-count-audit.json) · [早期报告和吞吐结果](platform/history/)

## 执行测试五

实测使用两台 x86-64 Linux 节点，各一张 MLU580。软件版本为 Python 3.10、PyTorch 2.4.0+cpu、`torch_mlu` 1.22.2+torch2.4.0、CNToolkit 3.15.7、CNRT 6.14.1、CNNL 1.28.6、CNCL 1.25.0，驱动 6.2.10。负载为 4 层 FP16 GPT，隐藏维度 4096，32 个注意力头，词表大小 50000，序列长度 256，全局 batch size 8，每步 4 个 micro-batch。

在两台节点检出相同版本，从分支根目录执行：

```bash
cp platform/config/node.env.example ~/arena-mlu-node.env
# 两台分别设置 rank 0、1，填写相同的 rank 0 内网地址和各自的网卡。
source ~/arena-mlu-node.env
bash platform/scripts/setup-venv.sh /absolute/path/to/torch_mlu-1.22.2+torch2.4.0-cp310-cp310-linux_x86_64.whl
```

两台节点依次启动采样，再依次启动测试：

```bash
bash platform/tests/mlu580/build-profile.sh
bash platform/tests/mlu580/run-test5.sh
```

如果已有同负载、同跨机拓扑的 profile，在 rank 0 配置 `ARENA_MLU_PROFILE`，两台直接运行 `run-test5.sh`。已有兼容环境可将 `ARENA_MLU_PYTHON` 指向虚拟环境的 Python。运行原试验的环境中，两台各自的配置为：

| 项目 | rank 0 | rank 1 |
| --- | --- | --- |
| 节点 | `cpu-04` | `cpu-07` |
| 已有 Python | `$HOME/arena-mlu-pt24.1dAFHZ/.venv/bin/python` | `$HOME/arena-mlu-pt24-cpu07/.venv/bin/python` |
| 已有 profile | `$HOME/arena-mlu-pt24.1dAFHZ/arena-mlu-dual-tuning/mlu580-dual-profile.pkl` | 由 rank 0 读取 |

| 输出 | 核对内容 |
| --- | --- |
| `TEST5_MLU_STAGE_PROBE_GRAPH_COUNTS` | TP2 每 rank 每步前向 32 次、反向 36 次 FP16 激活规约。 |
| `stage-probe-prices.json`、`vocab-communication.json` | 阶段反向重估输入和 TP2 词表通信采样。 |
| `stage-probe-selection.json` | 完整训练回放前保存的选案、估时和探针数据 SHA-256。 |
| `stage-probe-result.json` | 实测前反向、完整步、吞吐与 `ranking_matches`。 |

真机结果来自[归档的 v1 脚本](platform/history/arena-mlu580-test5-stage-probe-selection-v1.sh)。本分支把原先在 v1 运行时应用的两处选案修正写入 Crius 源码，并从三个交付目录启动同一组双候选流程。重排后的入口已在本地做源码等价性和启动编排检查，真机数据对应归档的 v1 运行。
