# Arena 测试五 · 天数智芯 MR-V100

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/天数MR-V100终次测试报告.docx) · [实测数据](platform/results/test5-mr-v100-368e096.json)

Arena 在双 MR-V100 上选择 TP2，让两张卡共同计算每一层。与本轮另一候选 PP2 [3,1] 相比，**完整训练步耗时缩短 9.68%**。本轮只比较这两种布局，未测均分流水 [2,2]。

## 选型与实测

单机双卡，NCCL。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **TP2 [4]** | `tp2` | 481.09 | 492.35 | 581.61 | 3,521.28 |
| PP2 [3,1] | `pp2_auto` | 511.58 | 543.73 | 643.94 | 3,180.43 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

TP2 的实测前反向比 PP2 [3,1] 快 51.39 ms，预测差距为 30.49 ms。两者排序一致。表中的吞吐由每步 2,048 个 token 和 JSON 中的完整步均值换算。

## 本平台的适配

- 通过 CoreX 的 CUDA 接口运行，保留共享权重，并校验分片损失及梯度。
- 核对混合精度训练的梯度反缩放和权重更新，确认训练确实改变了参数。

[查看 Crius 选型与训练改动](crius-torch/TEST5-SOURCE.md) · [查看 Megatron-LM 训练适配](Megatron-LM/TEST5-SOURCE.md)

## 复现入口

在宿主机上核对 CoreX 驱动目录并准备镜像。使用下方入口完成全部阶段。首次运行请先完成[环境配置](platform/README.md)，然后从仓库根目录执行。

```bash
bash platform/tests/mr-v100/run-test5.sh
```

查看输出目录内的 `stage-probe-result.json`。当 `ranking_matches` 为 `true`，说明预测选中的布局在本次实测中前反向最快。完整步耗时需单独核对。

已用[提交 368e096](https://github.com/clevstute/arena-accelerator-benchmarks/tree/368e096111840aa12634e9b11c3bd0dc632fd510) 在双卡复跑。当前正式运行路径沿用该版本的源码和脚本。
