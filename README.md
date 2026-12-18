# Arena 测试五 · 昇腾 910B3

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/昇腾910B3结题测试报告-v2.docx) · [实测数据](platform/results/test5-ascend-910b3-v2.json)

Arena 从三个候选中选中两张卡各算 2 层的方案。它与手工均分方案相同，**完整训练步为 222.30 ms**，比另一种流水分层 [3,1] 少 80.79 ms。

## 选型与实测

单机双卡，HCCL。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **PP2 [2,2]** | `pp2_uniform` | 99.59 | 144.04 | 222.30 | 9,212.65 |
| PP2 [3,1] | `pp2_auto` | 104.08 | 201.54 | 303.09 | 6,757.04 |
| TP2 [4] | `tp2` | 154.81 | 312.21 | 394.54 | 5,190.90 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

两个流水方案的并行度相同，区别是第 3 层放在哪张卡上。预测两者的前反向相差 4.50 ms，实测相差 57.50 ms。三个候选的顺序一致，但预测值均偏低。

## 本平台的适配

- 接入 TorchNPU 与 HCCL，在规划器中同时评估自动分层与均分分层。
- 适配随机数恢复、梯度裁剪与混合精度更新，核对实际分配给每张卡的层。

[查看 Crius 选型与训练改动](crius-torch/TEST5-SOURCE.md) · [查看 Megatron-LM 训练适配](Megatron-LM/TEST5-SOURCE.md)

## 复现入口

在宿主机上选择分配给本次实验的两张 NPU，准备好容器镜像后运行。首次运行请先完成[环境配置](platform/README.md)，然后从仓库根目录执行。

```bash
bash platform/tests/ascend910b3/run-test5.sh
```

查看输出目录内的 `stage-probe-result.json`。当 `ranking_matches` 为 `true`，说明预测选中的布局在本次实测中前反向最快。完整步耗时需单独核对。

实测来自 2026 年 12 月 11 日的三候选 v2 脚本。整理后的入口尚待双卡复跑。
