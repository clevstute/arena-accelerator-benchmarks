# Arena 测试五 · 国产加速卡上的负载分割优化

用两张卡训练同一个四层 GPT 模型，应该让两张卡共同计算每一层，还是各算几层？我们在四种国产加速卡上运行 Arena，先让它选择布局，再对各个候选进行独立训练。

**在四个平台上，Arena 都选中了本轮候选中训练最快的布局。** 天数智芯上，两张卡共同计算每一层更快。其余三个平台按层分工更快。

## 选择平台

点击平台名查看该分支的方案对照、代码改动、运行命令与报告。各平台采用不同的通信方式和机器配置，表中时间只用于同一平台内的布局比较。

| 平台与分支 | 运行环境 | 候选数 | Arena 选择 | 实测完整步 (ms) | 结果 |
| --- | --- | ---: | --- | ---: | --- |
| [寒武纪 MLU580](https://github.com/clevstute/arena-accelerator-benchmarks/tree/mlu580) | 2 台主机各 1 卡，CNCL | 2 | PP2 [3,1] | 488.26 | [实测数据](https://github.com/clevstute/arena-accelerator-benchmarks/blob/mlu580/platform/results/test5-mlu580-stage-probe.json) |
| [天数智芯 MR-V100](https://github.com/clevstute/arena-accelerator-benchmarks/tree/%E5%A4%A9%E6%95%B02080) | 单机双卡，NCCL | 2 | TP2 [4] | 581.61 | [实测数据](https://github.com/clevstute/arena-accelerator-benchmarks/blob/%E5%A4%A9%E6%95%B02080/platform/results/test5-mr-v100-368e096.json) |
| [摩尔线程 MTT S3000](https://github.com/clevstute/arena-accelerator-benchmarks/tree/%E6%91%A9%E5%B0%943000) | 单机双卡，Gloo 经 CPU 中转 | 2 | PP2 [3,1] | 1,738.60 | [实测数据](https://github.com/clevstute/arena-accelerator-benchmarks/blob/%E6%91%A9%E5%B0%943000/platform/results/test5-s3000-stage-probe-v2.json) |
| [昇腾 910B3](https://github.com/clevstute/arena-accelerator-benchmarks/tree/%E6%98%87%E8%85%BE910B3) | 单机双卡，HCCL | 3 | PP2 [2,2] | 222.30 | [实测数据](https://github.com/clevstute/arena-accelerator-benchmarks/blob/%E6%98%87%E8%85%BE910B3/platform/results/test5-ascend-910b3-v2.json) |

- **TP2 [4]**　两张卡共同计算全部 4 层，每张卡只算每层的一部分。
- **PP2 [3,1] / [2,2]**　两张卡按层分工，分别运行前 3 层与最后 1 层，或各运行 2 层。
- **对照范围**　四个平台都比较了 TP2 和 PP2 [3,1]，昇腾还加入 PP2 [2,2]。昇腾选中了手工均分方案，天数本轮未测均分。表中结果仅说明本轮候选中的最快方案。

## 实验做了什么

1. **适配训练。** 在四个平台接入设备、通信和混合精度优化器。回放时在两张卡上检查权重是否真的发生变化。
2. **修正通信计数。** TP2 每层都要合并两张卡的结果。对本次负载，每个进程每步有 32 次前向、36 次反向激活规约。修正建图规则后，用真机计数核对评分图。
3. **修正流水线估时。** 两张卡交替做前向与反向计算。把首尾的单向传输、中间的双向交换和等待较慢阶段的时间计入估算。
4. **测量各阶段的反向耗时。** 暂停参数更新，分别测量候选各阶段的反向计算。评分使用这些测量值，选型完成后再启动正式训练验证。

## 如何核对结果

使用 4 层 FP16 GPT 与模拟数据，隐藏维度 4,096，32 个注意力头，词表大小 50,000。全局批量 8，每步分成 4 个微批次，每批 2 条长度为 256 的序列。每个候选正式训练预热 2 步、计时 5 步。每步取两个进程较长的耗时，再求平均。

| 要核对的问题 | 在结果 JSON 中查看 |
| --- | --- |
| 训练验证之前选了什么 | `selected_before_training` 和 `forward_backward_ms` |
| 预测选中的方案是否前反向最快 | `ranking_matches` 和各方案的 `measured` → `forward_backward_ms` |
| 加上参数更新后谁更快 | 比较各方案的 `measured` → `full_step_ms`。吞吐为 2,048,000 除以完整步毫秒数，单位为 tokens/s。 |

## 从哪里接手

四个分支使用同一目录结构。要运行实验，先读分支首页和 `platform/README.md`。要核对代码，先读 `crius-torch/TEST5-SOURCE.md` 与 `Megatron-LM/TEST5-SOURCE.md`。两套上游源码的逐行差异在 `platform/patches/`。

天数已用仓库中的源码和启动脚本完成真机复跑。寒武纪、摩尔线程和昇腾的实测来自整理目录前的运行脚本，整理后的入口还需在对应硬件上复跑。
