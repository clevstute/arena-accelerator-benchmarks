# Arena 测试五 · 摩尔线程 MTT S3000

[四平台总览](https://github.com/clevstute/arena-accelerator-benchmarks/tree/main) · [复现指南](platform/README.md) · [结题报告](platform/reports/摩尔线程S3000结题测试报告-1dd7449.docx) · [实测数据](platform/results/test5-s3000-1dd7449.json)

Arena 选择 PP2，把前 3 层放在第一张卡，最后 1 层放在第二张卡。与手工 TP2 相比，**完整训练步耗时缩短 21.35%，吞吐提升 27.15%**。本轮只比较这两种布局，未测均分流水 [2,2]。

## 选型与实测

单机双卡，Gloo 经 CPU 中转。训练负载为 4 层 FP16 GPT，序列长度 256，全局批量为 8。Arena 先按预测的前反向耗时选型，再分别训练各候选，核对完整步耗时和吞吐。

| 布局 | 日志名称 | 预测前反向 (ms) | 实测前反向 (ms) | 完整步 (ms) | 吞吐 (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **PP2 [3,1]** | `pp2_auto` | 1,522.79 | 1,489.63 | 1,751.73 | 1,169.13 |
| TP2 [4] | `tp2` | 2,043.08 | 1,988.68 | 2,227.29 | 919.50 |

TP2 表示两张卡分摊每一层的计算。PP2 表示按层分工。方括号内是各阶段的层数，加粗的布局是 Arena 的选择。

Arena 预计 PP2 的前反向耗时比 TP2 少 520.29 ms，实测少 499.05 ms。计入参数更新后，PP2 每步仍节省 475.56 ms。每个布局独立训练一轮，预热 2 步、计时 5 步。吞吐按每步 2,048 个 token 除以完整步平均耗时（秒）计算。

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

已用[提交 1dd7449](https://github.com/clevstute/arena-accelerator-benchmarks/tree/1dd7449757cbbe473e1ad3d116455e1bc7c7376a) 在双卡复跑。当前正式运行路径沿用该版本的源码和脚本。
