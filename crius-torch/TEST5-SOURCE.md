# 昇腾 910B3 · Crius 选型与训练改动

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Megatron-LM 适配](../Megatron-LM/TEST5-SOURCE.md) · [Crius 补丁](../platform/patches/crius-test5.patch)

本目录基于 [DicardoX/crius-torch 的 mlu_bench 分支](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)。要了解选型为何改变，先看下面三处逻辑。要核对平台移植范围，直接看文件表。

## 选型依据

1. **TP2 每步需要多少次通信？** [bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) 在前向保留注意力输出投影及 MLP 第二层的权重标记，将匹配节点从 `contiguous` 改成 `matmul`。反向对 `weight_grad` 的 `skip_first_n` 从 4 改为 0，`interval` 从 4 改为 2。原规则少算通信，导致 TP2 估时偏低。
2. **流水线哪一段需要等待？** [profiler.py](crius/core/profiler.py) 按两阶段交替执行前向和反向的顺序计算耗时。开头传激活，中间交换激活和梯度，结尾回传梯度。两段同时工作时取较慢一侧的耗时。此公式适用于本实验中计算与通信不重叠的两阶段 1F1B 调度。
3. **每一段反向计算实际用多久？** [平台探针](../platform/tests/ascend910b3/stage_trial.py) 冻结权重并逐微批次计时，保留真实 TP 通信。测流水段时以本地张量代替接收的数据，跨段传输另行采样。每个微批次取同阶段较慢进程的时间，每步对 4 个微批次求平均，再取 5 个计时步的中位数。

前两处修正在 Crius 源码中。第三处由平台脚本的 `score()` 将各阶段反向测量值传给估时器。前向沿用图估算，词表通信单独计入。先保存选型，再对每个候选独立训练。`report()` 核对选型与实测排名。

本负载下，TP2 的 FP16 激活张量形状为 `[256, 2, 4096]`。对每个微批次，每个进程在前向做 8 次规约、反向做 9 次规约，每步合计前向 32 次、反向 36 次。换模型或层数时应重新核对计数，词表损失的 FP32 通信另算。

## 文件改动

| 文件 | 相对上游的修改 |
| --- | --- |
| [scripts/bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) | 注册 TorchNPU 并选择本地设备，按上述匹配规则插入 TP 通信。 |
| [crius/core/profiler.py](crius/core/profiler.py) | 按两个阶段的执行顺序，估算计算与通信不重叠时的 1F1B 耗时。 |
| [scripts/bench_megatron.py](scripts/bench_megatron.py) | 启用 TorchNPU，使用 NPU 设备，初始化列并行与行并行线性层，接入词表并行校验。 |
| [arena_ascend_vocab_check.py](arena_ascend_vocab_check.py) | 检查并标注 TP 权重分片轴，用双 rank 小词表对照 FP32 参考交叉熵与 logits 梯度。 |
| [crius/train_backend/megatron/gpt_model.py](crius/train_backend/megatron/gpt_model.py) | 使用继承的 Megatron-LM 词表并行交叉熵。 |
| [crius/train_backend/megatron/layers.py](crius/train_backend/megatron/layers.py) | 在连续化后的张量上执行 HCCL all-reduce，并返回同一个已规约张量。 |
| [crius/train_backend/megatron/utils.py](crius/train_backend/megatron/utils.py)、[crius/offline/offline_profiler.py](crius/offline/offline_profiler.py) | 训练和真实通信采样使用 HCCL。选案用的虚拟进程组沿用 Gloo。 |
| [crius/compile/graph/transform.py](crius/compile/graph/transform.py) | 在 NPU 上按静态输入尺寸执行 Dynamo 导出，满足 TorchNPU dropout 所需的具体尺寸。 |

## 平台脚本怎样接入

[候选生成](../platform/tests/ascend910b3/tune.py) 保留规划器的自动分层，并加入可用的均分方案。`stage_trial.py` 的 `discover()` 记录可用候选，再按各自分层采集数据。

[训练回放](../platform/tests/ascend910b3/replay.py) 按流水段分配层号，通过 HCCL 进行真实收发，并检查 FP32 主权重与对应 FP16 权重的变化。比较 [3,1] 和 [2,2] 时，应重点看第 3 层由哪一张卡执行。

## 从固定上游重建

日常复跑直接使用分支内的源码。若要核对改动，从本分支仓库根目录执行以下命令。它会在新目录内检出两个固定版本、应用补丁并复制同一分支的测试脚本，不改动当前检出目录。

```bash
(
  set -e
  root=$(pwd -P)
  work=$(mktemp -d)
  git clone --quiet --no-checkout https://github.com/DicardoX/crius-torch.git "$work/crius-torch"
  git clone --quiet --no-checkout https://github.com/DicardoX/Megatron-LM.git "$work/Megatron-LM"
  git -C "$work/crius-torch" checkout --detach f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505
  git -C "$work/Megatron-LM" checkout --detach 90cd925ed0842afd709b4bf63c56ee889f03323e
  git -C "$work/crius-torch" apply --check "$root/platform/patches/crius-test5.patch"
  git -C "$work/Megatron-LM" apply --check "$root/platform/patches/megatron-test5.patch"
  git -C "$work/crius-torch" apply "$root/platform/patches/crius-test5.patch"
  git -C "$work/Megatron-LM" apply "$root/platform/patches/megatron-test5.patch"
  cp -R "$root/platform" "$work/"
  printf 'Rebuilt in %s\n' "$work"
)
```

在输出目录内按[平台复现指南](../platform/README.md)配置环境并运行。两份补丁只覆盖框架源码，测试依赖的阶段探针、设备配置和启动脚本都在 `platform/` 中。
