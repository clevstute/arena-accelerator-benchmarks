# 寒武纪测试五使用的 Crius 源码

本目录来自 `DicardoX/crius-torch` 的 `mlu_bench` 分支，固定提交 `f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。[上游固定提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505) · [逐行补丁](../platform/patches/crius-test5.patch)

| 改动位置 | 用途 |
| --- | --- |
| [scripts/bench_parallel_tuner.py](scripts/bench_parallel_tuner.py) | TP 前向规约匹配从 `contiguous` 改为 `matmul`。反向 `skip_first_n` 从 4 改为 0，`interval` 从 4 改为 2。用 `--num-nodes 2 --num-mlus 1` 指定跨两个单卡节点的拓扑。 |
| [crius/core/profiler.py](crius/core/profiler.py) | 两级同步 1F1B 计入首尾单向通信和中间双向交换。在各时段按两级中较慢的一侧估算进度。 |
| [scripts/bench_megatron.py](scripts/bench_megatron.py) | 初始化列并行与行并行线性层的权重和偏置，复用原真机 smoke 中验证过的初始化。 |

前两项曾在通过真机验证的 v1 脚本运行时应用。当前交付在估时器原有入口调用它们。

[stage_trial.py](../platform/tests/mlu580/stage_trial.py) 对 `TP2 [4]` 与 `PP2 [3,1]` 运行冻结权重的探针。TP2 保留真实 CNCL 规约。PP2 以本地张量填充流水边界的接收，阶段间真实通信由独立 P2P profile 提供。探针逐 micro-batch 记录设备事件，对同一 micro-batch 取阶段参与 rank 的最大反向耗时。每个计时步平均四个 micro-batch，再取五步的中位数替换原反向估时。TP2 词表交叉熵的通信耗时来自三次 FP32 规约的单独采样。

选案落盘之后，两种布局分别从头启动完整训练回放。回放使用真实 CNCL 通信和更新，沿用 v1 的连续激活规约、Megatron 词表并行交叉熵、固定 loss scale 为 1，以及实际流水段的层编号检查。[平台入口和结果](../README.md)

## 从固定上游源码重建

在两份已检出到固定提交的上游源码中分别应用补丁。把 `package_root` 设为本交付包的绝对路径。

```bash
git -C /path/to/upstream/crius-torch apply --check "$package_root/platform/patches/crius-test5.patch"
git -C /path/to/upstream/crius-torch apply "$package_root/platform/patches/crius-test5.patch"
git -C /path/to/upstream/Megatron-LM apply --check "$package_root/platform/patches/megatron-test5.patch"
git -C /path/to/upstream/Megatron-LM apply "$package_root/platform/patches/megatron-test5.patch"
```
