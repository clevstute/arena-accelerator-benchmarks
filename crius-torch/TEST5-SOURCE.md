# 天数智芯 MR-V100 · Crius 选型与训练改动

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Megatron-LM 适配](../Megatron-LM/TEST5-SOURCE.md) · [Crius 补丁](../platform/patches/crius-test5.patch)

本目录基于 [DicardoX/crius-torch 的 mlu_bench 分支](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)。要了解选型为何改变，先看下面三处逻辑。要核对平台移植范围，直接看文件表。

## 选型依据

1. **TP2 每步需要多少次通信？** [bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) 在前向保留注意力输出投影及 MLP 第二层的权重标记，将匹配节点从 `contiguous` 改成 `matmul`。反向对 `weight_grad` 的 `skip_first_n` 从 4 改为 0，`interval` 从 4 改为 2。原规则少算通信，导致 TP2 估时偏低。
2. **流水线哪一段需要等待？** [profiler.py](crius/core/profiler.py) 按两阶段交替执行前向和反向的顺序计算耗时。开头传激活，中间交换激活和梯度，结尾回传梯度。两段同时工作时取较慢一侧的耗时。此公式适用于本实验中计算与通信不重叠的两阶段 1F1B 调度。
3. **每一段反向计算实际用多久？** [平台探针](../platform/tests/mr-v100/arena_mr_stage_probe.py) 冻结权重并逐微批次计时，保留真实 TP 通信。测流水段时以本地张量代替接收的数据，跨段传输另行采样。每个微批次取同阶段较慢进程的时间，每步对 4 个微批次求平均，再取 5 个计时步的中位数。

前两处修正在 Crius 源码中。第三处由平台脚本的 `score()` 将各阶段反向测量值传给估时器。前向沿用图估算，词表通信单独计入。先保存选型，再对每个候选独立训练。`report()` 核对选型与实测排名。

本负载下，TP2 的 FP16 激活张量形状为 `[256, 2, 4096]`。对每个微批次，每个进程在前向做 8 次规约、反向做 9 次规约，每步合计前向 32 次、反向 36 次。换模型或层数时应重新核对计数，词表损失的 FP32 通信另算。

## 文件改动

| 文件 | 相对上游的修改 |
| --- | --- |
| [scripts/bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) | 使用 CoreX 的 CUDA 接口，按上述匹配规则插入 TP 通信。 |
| [crius/core/profiler.py](crius/core/profiler.py) | 按两个阶段的执行顺序，估算计算与通信不重叠时的 1F1B 耗时。 |
| [scripts/bench_megatron.py](scripts/bench_megatron.py) | 保留准备训练环境时补上的列并行、行并行线性层初始化。在 CoreX 使用 `cuda`，并在模型创建后调用测试脚本里的词表并行校验。 |
| [crius/train_backend/megatron/gpt_model.py](crius/train_backend/megatron/gpt_model.py) | 移除 Crius 对语言模型损失的重写，调用继承的 Megatron-LM 词表并行交叉熵。 |
| [crius/loader/model/shadow_loader.py](crius/loader/model/shadow_loader.py) | 将模型迁移到目标设备时按参数及 buffer 的对象身份转换和重新绑定，保留共享参数关系。 |

## 平台脚本怎样接入

[源码准备](../platform/scripts/prepare-source.sh) 把 [arena_mr_vocab_check.py](../platform/scripts/arena_mr_vocab_check.py) 复制进运行副本。`bench_megatron.py` 在 `setup_model(model)` 前调用 `validate_training_model(model)`。自写脚本也要提供此模块。

- 列并行权重与偏置标记为第 0 维切分，行并行权重标记为第 1 维切分。用小词表对比两卡分片与 FP32 完整词表的损失及梯度。
- [训练与采样](../platform/scripts/arena-iluvatar-test5-4layer-vocab-cost.sh) 固定 `loss_scale=1`，将反缩放系数设为同设备的 1，校验有效梯度与权重更新。
- [核对通信计数](../platform/tests/mr-v100/verify_rule_scores.py) 比较图节点数、实测次数和每次计费。查看 `tp-counts.json` 可定位哪个阶段出现偏差。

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
