# Arena 测试五 · 寒武纪 MLU580

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/寒武纪MLU580结题测试报告-v2.docx) · [实测数据](platform/results/test5-mlu580-stage-probe.json)

两台主机各用一张卡。Arena 把前 3 层放在第一台、最后 1 层放在第二台。与手工 TP2 相比，**训练吞吐达到 5.75 倍**。这一差距对应本次跨机通信环境。

## 选型与实测

2 台主机各 1 卡，CNCL。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **PP2 [3,1]** | `pp2_auto` | 320.50 | 338.31 | 488.26 | 4,194.48 |
| TP2 [4] | `tp2` | 2,639.01 | 2,678.63 | 2,809.23 | 729.03 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

TP2 需要在每层内部跨机合并结果。PP2 把通信集中在分层边界。两者的实测前反向耗时相差 2,340.32 ms，解释了完整步耗时差距中的大部分。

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

实测来自双机 v1 脚本。整理后的入口尚待双机复跑。
