# Arena 测试五 · 摩尔线程 MTT S3000

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/摩尔线程S3000结题测试报告-v2.docx) · [实测数据](platform/results/test5-s3000-stage-probe-v2.json)

Arena 选择把前 3 层放在第一张卡、最后 1 层放在第二张卡。相比手工 TP2，**吞吐提升 27.94%**。两张卡通过 CPU 中转数据，这个结果只代表该通信方式。

## 选型与实测

单机双卡，Gloo 经 CPU 中转。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **PP2 [3,1]** | `pp2_auto` | 1,511.24 | 1,475.64 | 1,738.60 | 1,177.96 |
| TP2 [4] | `tp2` | 1,880.56 | 1,984.33 | 2,224.42 | 920.69 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

TP2 每步要多次经 CPU 合并两卡结果，漏算会使它显得过快。修正后，Arena 预计 PP2 省 369.32 ms 的前反向时间，实测省 508.68 ms。预测选对了布局，仍低估了差距。

## 本平台的适配

- 把张量、随机数和计时迁移到 MUSA。用 Gloo 经 CPU 中转规约、广播和流水收发。
- 为 MUSA 适配优化器和梯度缓冲区，并在每步检查实际权重变化。

[查看 Crius 选型与训练改动](crius-torch/TEST5-SOURCE.md) · [查看 Megatron-LM 训练适配](Megatron-LM/TEST5-SOURCE.md)

## 复现入口

在已有双卡 MUSA 容器的宿主机上运行。先核对容器名、虚拟环境和 SDK 路径。首次运行请先完成[环境配置](platform/README.md)，然后从仓库根目录执行。

```bash
bash platform/tests/s3000/run-test5.sh
```

查看输出目录内的 `stage-probe-result.json`。当 `ranking_matches` 为 `true`，说明预测选中的布局在本次实测中前反向最快。完整步耗时需单独核对。

实测来自 2026 年 12 月 7 日的双卡 v2 脚本。整理后的入口尚待双卡复跑。
