# Arena 测试五 · 寒武纪 MLU580

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/寒武纪MLU580结题测试报告-9530790.docx) · [实测数据](platform/results/test5-mlu580-9530790.json)

Arena 选中 PP2 [3,1]，让第一台主机计算前 3 层，第二台计算最后 1 层。与手工 TP2 相比，**完整训练步耗时缩短 82.60%，吞吐提升 474.67%（达到 5.75 倍）**。本轮只比较这两种跨机布局，未测试均分流水 [2,2]。

## 选型与实测

2 台主机各 1 卡，CNCL。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **PP2 [3,1]** | `pp2_auto` | 323.24 | 338.78 | 488.98 | 4,188.27 |
| TP2 [4] | `tp2` | 2,639.94 | 2,679.55 | 2,810.04 | 728.82 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

TP2 需要在每层内部跨机合并结果。PP2 将主要的跨机通信集中在分层边界。Arena 预计 PP2 的前反向耗时比 TP2 少 2,316.69 ms，实测少 2,340.78 ms。计入参数更新后，每步节省 2,321.05 ms。

每个布局各预热 2 步、计时 5 步，每个进程完成 7 次优化器更新。PP2 最慢一步为 499.53 ms，TP2 最快一步为 2,776.43 ms。吞吐按每步 2,048 个 token 除以完整步平均耗时（秒）计算。

## 本平台的适配

- 将两台单卡主机建成一个训练组，分别测量跨机规约与流水收发。
- 补全并行层权重初始化，让优化器能识别 MLU 参数并裁剪梯度。

[查看 Crius 选型与训练改动](crius-torch/TEST5-SOURCE.md) · [查看 Megatron-LM 训练适配](Megatron-LM/TEST5-SOURCE.md)

## 复现入口

两台主机都需设置节点编号和网络地址。两台先一起采样。等两边都完成后，再一起启动训练。首次运行请先完成[环境配置](platform/README.md)，然后从仓库根目录执行。

```bash
bash platform/tests/mlu580/build-profile.sh
bash platform/tests/mlu580/run-test5.sh
```

查看输出目录内的 `stage-probe-result.json`。当 `ranking_matches` 为 `true`，说明预测选中的布局在本次实测中前反向最快。完整步耗时需单独核对。

本次在两台 MLU580 主机上运行[提交 9530790](https://github.com/clevstute/arena-accelerator-benchmarks/tree/9530790ad6deb9519b85eed886ab7437c26feed4) 的采样与训练入口。[复跑记录](platform/results/test5-mlu580-9530790-evidence-rank0.json) 包含两端探针、训练前的选型和两个布局的逐步耗时。
