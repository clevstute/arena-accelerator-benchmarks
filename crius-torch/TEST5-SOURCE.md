# 昇腾测试五使用的 Crius 源码

本目录基于 DicardoX/crius-torch 的 `mlu_bench` 分支，固定提交为 `f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。交付树以原昇腾验证包为底，把 v2 实测脚本加到运行副本里的两处选案改动直接写进对应源码文件。[上游固定提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505) · [逐行补丁](../platform/patches/crius-test5.patch)

## 源码改动

| 路径 | 用途与改动 |
| --- | --- |
| [scripts/bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) | 注册 TorchNPU 并选择 NPU。TP 前向规约匹配从 `contiguous` 改为 `matmul`。TP 反向规约的 `skip_first_n` 从 4 改为 0，`interval` 从 4 改为 2。 |
| [crius/core/profiler.py](crius/core/profiler.py) | 增加两级、计算与通信无重叠的 1F1B 公式。区分首尾单向通信及中间双向交换，在各时段使用两级计算的最大值。 |
| [scripts/bench_megatron.py](scripts/bench_megatron.py) | 启用 TorchNPU，使用 NPU 设备，初始化列并行与行并行线性层，接入词表并行校验。 |
| [arena_ascend_vocab_check.py](arena_ascend_vocab_check.py) | 检查并标注 TP 权重分片轴，用双 rank 小词表对照 FP32 参考交叉熵与 logits 梯度。 |
| [crius/train_backend/megatron/gpt_model.py](crius/train_backend/megatron/gpt_model.py) | 使用继承的 Megatron-LM 词表并行交叉熵。 |
| [crius/train_backend/megatron/layers.py](crius/train_backend/megatron/layers.py) | 在连续化后的张量上执行 HCCL all-reduce，并返回同一个已规约张量。 |
| [crius/train_backend/megatron/utils.py](crius/train_backend/megatron/utils.py)、[crius/offline/offline_profiler.py](crius/offline/offline_profiler.py) | 训练和真实通信采样使用 HCCL。选案用的虚拟进程组沿用 Gloo。 |
| [crius/compile/graph/transform.py](crius/compile/graph/transform.py) | 在 NPU 上按静态输入尺寸执行 Dynamo 导出，满足 TorchNPU dropout 所需的具体尺寸。 |

## 三项修正怎样影响选案

1. **修正规约建图。** 早期昇腾计数审计在 TP2 每 rank 每步观测到 32 次前向和 36 次反向 activation all-reduce，旧图分别只计 0 次和 16 次。更新后的脚本核对实际执行和评分图，要求二者都达到 `32/36`。此处张量为 `[256,2,4096]` 的 FP16 激活，词表损失的 FP32 规约另外建模。
2. **修正两级流水估时。** `[3,1]` 和 `[2,2]` 的各级工作量不同。公式按两级真实 1F1B 次序约束计算，考虑首个激活发送、中间的激活与梯度交换、末尾梯度返回，以及每个时段的较慢一侧。每条边的单向和双向 HCCL 成本由通信采样得到。
3. **用阶段探针更新反向成本。** [stage_trial.py](../platform/tests/ascend910b3/stage_trial.py) 对 planner 返回的每个可用布局各运行两 rank。它保留前反向计算和 TP 规约，跳过底层优化器更新，并检查抽样权重保持不变。观察 PP2 时，以本地张量填充流水边界的接收，并暂停探针的最终梯度归并。P2P 成本在公式中由独立的 HCCL 样本提供。

阶段探针逐 micro-batch 记录设备事件。每个阶段对同一 micro-batch 取参与 rank 的最大反向耗时，对一步的四个 micro-batch 取均值，再取五个计时步的中位数。计时前预热两个步。评分时替换各阶段的反向输入，前向沿用算子图与词表通信估时，PP 边界沿用独立的 P2P 采样。

[tune.py](../platform/tests/ascend910b3/tune.py) 保留昇腾原有的候选生成策略。它在原 planner 生成的自动分层之外保留可用的均匀分层。本轮三个候选为 `TP2 [4]`、`PP2 [3,1]` 与 `PP2 [2,2]`。它同时处理虚拟图所需的词表损失占位和共享参数迁移。真实训练使用 Megatron-LM 的词表并行损失。

评分保存 `stage-probe-selection.json` 后，[replay.py](../platform/tests/ascend910b3/replay.py) 为每个候选重新启动真实双卡训练，用原生 HCCL 通信并验证各 rank 的 7 次权重更新。完整步与吞吐在这一阶段测得。真机结果中，`PP2 [2,2]` 估计前反向为 99.59 ms，实测为 144.04 ms，三个候选的排序一致。[真机结果](../platform/results/test5-ascend-910b3-v2.json)

## 从上游提交重建

在有上游仓库访问权限的机器上，从本交付包根目录执行。两个补丁均已在对应的存档上游基线执行应用检查，重建后的源码逐文件与交付树的源码内容一致。

```bash
package_root=$(pwd -P)
work=$(mktemp -d)
git clone https://github.com/DicardoX/crius-torch.git "$work/crius-torch"
git clone https://github.com/DicardoX/Megatron-LM.git "$work/Megatron-LM"
git -C "$work/crius-torch" checkout --detach f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505
git -C "$work/Megatron-LM" checkout --detach 90cd925ed0842afd709b4bf63c56ee889f03323e
git -C "$work/crius-torch" apply --check "$package_root/platform/patches/crius-test5.patch"
git -C "$work/Megatron-LM" apply --check "$package_root/platform/patches/megatron-test5.patch"
git -C "$work/crius-torch" apply "$package_root/platform/patches/crius-test5.patch"
git -C "$work/Megatron-LM" apply "$package_root/platform/patches/megatron-test5.patch"
```

容器启动、依赖准备、profile 采集与完整复现命令见[根 README](../README.md)。
