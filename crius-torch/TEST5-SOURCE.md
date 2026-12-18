# 摩尔线程 MTT S3000 · Crius 选型与训练改动

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Megatron-LM 适配](../Megatron-LM/TEST5-SOURCE.md) · [Crius 补丁](../platform/patches/crius-test5.patch)

本目录基于 [DicardoX/crius-torch 的 mlu_bench 分支](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)。要了解选型为何改变，先看下面三处逻辑。要核对平台移植范围，直接看文件表。

## 选型依据

1. **TP2 每步需要多少次通信？** [bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) 在前向保留注意力输出投影及 MLP 第二层的权重标记，将匹配节点从 `contiguous` 改成 `matmul`。反向对 `weight_grad` 的 `skip_first_n` 从 4 改为 0，`interval` 从 4 改为 2。原规则少算通信，导致 TP2 估时偏低。
2. **流水线哪一段需要等待？** [profiler.py](crius/core/profiler.py) 按两阶段交替执行前向和反向的顺序计算耗时。开头传激活，中间交换激活和梯度，结尾回传梯度。两段同时工作时取较慢一侧的耗时。此公式适用于本实验中计算与通信不重叠的两阶段 1F1B 调度。
3. **每一段反向计算实际用多久？** [平台探针](../platform/tests/s3000/stage_trial.py) 冻结权重并逐微批次计时，保留真实 TP 通信。测流水段时以本地张量代替接收的数据，跨段传输另行采样。每个微批次取同阶段较慢进程的时间，每步对 4 个微批次求平均，再取 5 个计时步的中位数。

前两处修正在 Crius 源码中。第三处由平台脚本的 `score()` 将各阶段反向测量值传给估时器。前向沿用图估算，词表通信单独计入。先保存选型，再对每个候选独立训练。`report()` 核对选型与实测排名。

本负载下，TP2 的 FP16 激活张量形状为 `[256, 2, 4096]`。对每个微批次，每个进程在前向做 8 次规约、反向做 9 次规约，每步合计前向 32 次、反向 36 次。换模型或层数时应重新核对计数，词表损失的 FP32 通信另算。

## 文件改动

| 文件 | 相对上游的修改 |
| --- | --- |
| [scripts/bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) | 在 CPU 上构建模型计算图，按上述匹配规则插入 TP 通信。 |
| [crius/core/profiler.py](crius/core/profiler.py) | 按两个阶段的执行顺序，估算计算与通信不重叠时的 1F1B 耗时。 |
| [scripts/bench_megatron.py](scripts/bench_megatron.py) | 使用当前 rank 的 MUSA 设备，设置模型并行随机数种子。初始化列并行和行并行线性层，分别标记分片轴 0 和 1，列并行 bias 也标记为轴 0。开启训练步计时。 |
| [crius/train_backend/megatron/gpt_model.py](crius/train_backend/megatron/gpt_model.py) | 移除 Crius 对语言模型损失的重写，训练使用继承的 Megatron-LM 词表并行交叉熵。 |
| [crius/train_backend/megatron/attention.py](crius/train_backend/megatron/attention.py) | 注意力 dropout 使用 Megatron 的模型并行随机数跟踪器。 |
| [crius/train_backend/megatron/layers.py](crius/train_backend/megatron/layers.py) | 张量并行规约前整理连续布局，再通过 `torch.distributed.all_reduce` 调用规约。 |
| [crius/train_backend/megatron/utils.py](crius/train_backend/megatron/utils.py) | 设置本地 MUSA 设备，使用 Gloo 初始化实际训练进程组。 |
| [crius/train_backend/megatron/training/p2p_communication.py](crius/train_backend/megatron/training/p2p_communication.py) | 在 MUSA 上创建流水接收张量和形状张量，按现有批量通信路径同步本地设备。 |
| [crius/train_backend/megatron/training/schedules.py](crius/train_backend/megatron/training/schedules.py) | 流水调度中的 token 计数及接收缓冲区按本地 MUSA 设备创建。 |
| [crius/train_backend/megatron/training/trainer.py](crius/train_backend/megatron/training/trainer.py) | 使用 MUSA 同步与溢出检查张量。 |
| [crius/train_backend/megatron/training/utils.py](crius/train_backend/megatron/training/utils.py) | 模型、输入和广播缓冲区使用 MUSA。用 MUSA 事件和同步实现训练计时。 |

## 平台脚本怎样接入

[设备绑定](../platform/tests/s3000/arena_s3000_device.py) 按 `LOCAL_RANK` 选择 `musa:0` 或 `musa:1`。自写脚本需把 `platform/tests/s3000` 和两套源码目录放入 `PYTHONPATH`。

- [规约与广播](../platform/tests/s3000/run_arena_s3000.py) 中的 `configure_host_staged_collectives()` 把设备张量送到 CPU。半精度激活在 CPU 上转换为 FP32 做规约，再按原类型写回。
- [训练回放](../platform/tests/s3000/benchmark.py) 中的 `host_staged_p2p()` 处理流水边界收发。`partition_layers()` 决定各进程的层编号。回放同时检查损失、参数更新和实际分层。
- [评分入口](../platform/tests/s3000/tune.py) 在 CPU 上建图。建图时以未分片的交叉熵占位，真实训练使用词表并行损失，评分另计词表的三次通信。

## 自行采样时的参数

| 采样项目 | 配置 |
| --- | --- |
| 算子 | FP16 GEMM、BMM、BAddBMM、LayerNorm、Dropout、MaskedFill、Softmax |
| 单机双卡规约 | `n1__gs2`，依次测量 2、512、65,536、2,097,152、16,777,216、67,108,864 和 204,800,000 个元素 |
| 流水边界 | 2,097,152 个 FP16 元素，分别测前向发送、反向传输和双向交换 |
| 基础采样 | 预热 3 次、计时 7 次 |
| 词表通信 | FP32 张量形状为 `[256, 2]`，每次依次做 MAX、SUM、SUM。预热 10 次、计时 50 次，每次取较慢进程，再求平均 |

训练使用随机种子 1234。全局批量 8、序列长度 256、隐藏维度 4,096、32 个注意力头、词表大小 50,000。数据集扩展需在目标环境按当前 Python 的 `EXT_SUFFIX` 与 pybind11 头文件重新编译。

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
