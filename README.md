# Arena 测试五 · 昇腾 910B3

单机双昇腾 910B3 的三候选真机复测通过。Arena 在训练回放前选中均分流水 `PP2 [2,2]`。独立回放测得该布局的前反向耗时与完整训练步耗时均为三个候选中最短。

| 目录 | 交付内容 |
| --- | --- |
| [crius-torch/](crius-torch/) | 完整 Crius 源码，含昇腾适配、TP 规约建图和两级 1F1B 估时修正。[源码来源和改动](crius-torch/TEST5-SOURCE.md) |
| [Megatron-LM/](Megatron-LM/) | 配套的完整 Megatron-LM 源码，含 NPU 随机数状态、混合精度优化器及梯度裁剪适配。[源码来源和改动](Megatron-LM/TEST5-SOURCE.md) |
| [platform/](platform/) | 主机配置、容器与依赖准备、算子和通信采样、阶段探针、回放脚本、逐行补丁和实测材料。 |

## 为什么修改

早期 Arena 以原有前反向估时选中 `PP2 [3,1]`。在同轮三候选实测中，`[3,1]` 的前反向最短，完整步用时 200.98 ms，`[2,2]` 的完整步用时 186.28 ms。另一次完整步标定实验把步首和步尾开销计入预测后选中了 `[2,2]`。[早期三候选结果](platform/results/test5-ascend-original.json) · [完整步标定结果](platform/results/test5-ascend-full-step-calibration.json)

本次复测使用三项改动。Crius 修正 TP2 的规约建图和两级 1F1B 的估时，平台脚本用冻结权重的阶段探针替换各阶段反向估时。选案目标是前反向耗时，完整步和吞吐由独立训练回放测得。昇腾 planner 生成原有的候选，包括自动分层和均分分层。[两处源码修正及探针细节](crius-torch/TEST5-SOURCE.md)

## 三候选真机复测

| 布局 | TP/PP/DP | 预测前反向（ms） | 实测前反向（ms） | 实测完整步（ms） | 吞吐（tokens/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| 均分 PP2 `[2,2]` | `1/2/1` | **99.59** | **144.04** | **222.30** | **9,212.65** |
| 自动 PP2 `[3,1]` | `1/2/1` | 104.08 | 201.54 | 303.09 | 6,757.04 |
| TP2 `[4]` | `2/1/1` | 154.81 | 312.21 | 394.54 | 5,190.90 |

`[2,2]` 相对 `[3,1]` 的预测优势为 4.50 ms，本轮前反向实测优势为 57.50 ms。预测和实测的三个名次一致，绝对估时仍偏低。与此前两候选运行相比，`[3,1]` 的预测约为 104 ms，两轮实测分别为 121.26 ms 和 201.54 ms。表中领先幅度对应本轮运行。[真机控制台结果](platform/results/test5-ascend-910b3-v2.json) · [结题测试报告](platform/reports/昇腾910B3结题测试报告-v2.docx)

## 执行测试五

实测环境为 aarch64 Linux 宿主机、两张 64 GiB 昇腾 910B3、Ubuntu 22.04 ARM64 容器、CANN 8.2.RC1、Python 3.11、PyTorch 2.6.0+cpu、TorchNPU 2.6.0 和原生 HCCL。工作负载是 4 层 FP16 GPT，使用 MockGPTDataset，隐藏维度 4096，注意力头数 32，词表大小 50000。序列长度 256，全局 batch size 为 8，每步 4 个 micro-batch，每个 2 个样本。

在有 Docker 和昇腾驱动的主机上解压本包。从包含此 README 的目录执行，先按本机分配选择两张 NPU。脚本将源码副本和各候选的实验输出写入容器中新建的试验目录。

```bash
cp platform/config/node.env.example ~/arena-ascend-node.env
# 编辑容器名称、驱动路径和分配的 NPU 序号
source ~/arena-ascend-node.env
docker image inspect "$ARENA_ASCEND_IMAGE" >/dev/null 2>&1 || \
    docker pull --platform linux/arm64 "$ARENA_ASCEND_IMAGE"
bash platform/tests/ascend910b3/run-test5.sh
```

也可复用已有容器及同机同负载的采样。将容器名设为已有名称，传入容器内包含 `profile-ascend.pkl` 和 `vocab-communication.json` 的绝对路径。三候选真机复测复用了原昇腾测试的 `results/run.t0F79l` 采样。

```bash
bash platform/tests/ascend910b3/run-test5.sh \
    --profile-dir /root/arena-ascend-test5/results/run.t0F79l
```

| 输出 | 核对内容 |
| --- | --- |
| `TEST5_ASCEND_STAGE_PROBE_CANDIDATES` | planner 实际生成的候选、分层与可用性。 |
| `probe-*-rank*.json`、`stage-probe-prices.json` | 各 rank 的阶段探针采样和各布局的反向输入。 |
| `TEST5_ASCEND_STAGE_PROBE_GRAPH_COUNTS` | TP2 评分图每 rank 每步前向 32 次、反向 36 次 activation all-reduce。探针也会校验同样的真实调用次数。 |
| `stage-probe-selection.json` | 开始正式回放前的估时、选案及探针数据 SHA-256。 |
| `stage-probe-result.json` | 对照估时、独立回放、每 rank 7 次更新校验和 `ranking_matches`。 |

每个布局的探针和独立回放各预热 2 步、计时 5 步。回放对每步取两 rank 的最大耗时，再对计时步取均值。吞吐按每步 2048 个 token 除以完整步均值计算。

真机结果来自 `arena-ascend-test5-stage-probe-selection-v2.sh`。本交付包的入口将相同的探针、评分和回放程序装配到三个源码目录上，提供从本分支准备容器和采样的命令。目录重排后的入口已进行本地模拟验证，真机汇总对应原 v2 运行。两处选案源码的本地重建校验值见 [源文件 SHA-256](platform/results/source-sha256.json)。
