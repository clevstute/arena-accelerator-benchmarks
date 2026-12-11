# Arena 测试五 · 天数智芯 MR-V100

测试五验证 Arena 能否选出更快的并行布局。测试使用单机双 MR-V100，4 层 FP16 GPT，序列长度 256，全局 batch size 8，每步 4 个 micro-batch。

| 目录 | 内容 |
| --- | --- |
| [crius-torch/](crius-torch/) | 基于 `mlu_bench` 的 Crius 源码，已写入天数适配、TP 建图和两段 1F1B 估时改动。[来源及改动](crius-torch/TEST5-SOURCE.md) |
| [Megatron-LM/](Megatron-LM/) | 配套的 Megatron-LM 源码，包含准备寒武纪训练环境时应用的优化器补丁。[来源及改动](Megatron-LM/TEST5-SOURCE.md) |
| [platform/](platform/) | 天数主机配置、适配和测试脚本、结题报告及日志摘要。 |

两套源码由固定的上游提交和有记录的实验改动重建。从本分支运行时，脚本直接复制这两个源码目录到工作区，并在运行副本中编译依赖。如果要从学长的上游仓库重建源码，或自行编写测试脚本，请参阅 [独立复现说明](crius-torch/TEST5-SOURCE.md)。

## 执行测试五

在有两张 MR-V100 的 Linux 主机上执行。主机需要 Docker、Python 3、CoreX 驱动库和 `/dev/iluvatar0`、`/dev/iluvatar1`、`/dev/itrctl` 设备访问权限。实测环境为 CoreX 5.0.0、PyTorch 2.10.0 和 Python 3.12。源码准备会在容器中安装 `sentencepiece==0.2.1` 和 `pybind11==2.13.6`，并编译 Megatron-LM 数据集扩展。容器缺少编译工具或 Python 头文件时会通过 APT 补齐。

获取 [实测源码提交 368e096](https://github.com/clevstute/arena-accelerator-benchmarks/tree/368e096111840aa12634e9b11c3bd0dc632fd510)。如天数主机无法访问 GitHub，可先在能联网的机器下载源码，传到主机后解压。进入包含本 README 的源码目录后运行以下命令。

```bash
cp platform/config/node.env.example ~/arena-mrv100-node.env
# 按主机情况编辑工作目录和 CoreX 驱动路径
source ~/arena-mrv100-node.env
docker image inspect "$ARENA_MR_IMAGE" >/dev/null 2>&1 || docker pull "$ARENA_MR_IMAGE"
bash platform/tests/mr-v100/run-test5.sh
```

脚本先运行四层训练对照、采集算子和通信成本、核对 TP 通信次数，再在 `TP/PP/DP = 2/1/1 [4]` 和 `1/2/1 [3,1]` 两个候选上进行阶段采样。Arena 使用阶段探针测得的反向耗时选型，随后独立训练两个布局验证排名。每个候选预热 2 步、计时 5 步，并验证两个 rank 均执行 7 次优化器更新。

| 输出 | 检查项 |
| --- | --- |
| `TEST5_MR_T1_LOG_DIR` | 本轮各阶段日志。 |
| `TEST5_MR_STAGE_PROBE_DIR` 下的 `tp-counts.json` | TP2 每个 rank 每步 32 次前向、36 次反向 activation all-reduce。 |
| 同目录的 `stage-probe-result.json` | `ranking_matches: true` 表示 Arena 选型与实测前后向最快布局相符。 |

如需复用阶段诊断，可运行 `bash platform/tests/mr-v100/run-test5.sh --stage-diagnosis /path/to/diagnosis`。诊断目录和其中的 `source-directory.txt` 指向的工作目录需仍然可读。

## 双 MR-V100 复跑结果

源码提交 `368e096111840aa12634e9b11c3bd0dc632fd510` 在双 MR-V100 上复跑通过。Arena 选中 `tp2`，独立训练回放中该布局的前后向耗时也最短。`ranking_matches` 为 `true`。

| 布局 | Arena 估算前后向（ms） | 实测前后向（ms） | 实测完整步（ms） |
| --- | ---: | ---: | ---: |
| `tp2`，`2/1/1 [4]` | 481.09 | 492.35 | 581.61 |
| `pp2_auto`，`1/2/1 [3,1]` | 511.58 | 543.73 | 643.94 |

相比同轮 `pp2_auto`，`tp2` 的实测前后向少 51.39 ms（9.45%），完整步少 62.33 ms（9.68%）。Arena 估算两者的前后向差距为 30.49 ms。新版 [结题测试报告（368e096 真机复跑）](platform/reports/天数MR-V100结题测试报告-368e096.docx) 记录本次代码改动、运行步骤和对照结果。完整结果字段见 [复跑结果 JSON](platform/results/test5-mr-v100-368e096.json)。

## 历史记录

早期三候选测试保留在 [历史结题测试报告（2026 年 11 月 26 日）](platform/reports/天数MR-V100结题测试报告.docx) 和 [控制台摘要](platform/results/summary-from-console.json)。
