# 天数测试五使用的 Crius 源码

本目录来自 DicardoX/crius-torch 的 `mlu_bench` 分支，基线提交为
`f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。该提交逐文件对应当时保存的上游源码包。
目录保留了上游的源码和 README。[上游分支](https://github.com/DicardoX/crius-torch/tree/mlu_bench)
[固定提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)

| 相对路径 | 相对上游的改动 |
| --- | --- |
| `scripts/bench_megatron.py` | 保留准备训练环境时补上的列并行、行并行线性层初始化。在 CoreX 使用 `cuda`，并在模型创建后调用测试脚本里的词表并行校验。 |
| `crius/train_backend/megatron/gpt_model.py` | 移除 Crius 对语言模型损失的重写，调用继承的 Megatron-LM 词表并行交叉熵。 |
| `crius/loader/model/shadow_loader.py` | 将模型迁移到目标设备时按参数及 buffer 的对象身份转换和重新绑定，保留共享参数关系。 |
| `scripts/bench_parallel_tuner.py` | 在 CoreX 使用 `cuda`。TP 前向规约从匹配 `contiguous` 改为匹配 `matmul`，TP 反向规约将 `skip_first_n` 从 4 改为 0，将 `interval` 从 4 改为 2。 |
| `crius/core/profiler.py` | 为两阶段且通信与计算不重叠的 1F1B 调度增加估时公式，计入首尾单向通信和中间双向通信。 |

这两处选型修正曾由通过测试时的脚本在运行时应用。这里将对应规则和公式放进源码。阶段探针采样、反向耗时替换和训练回放在 [天数测试脚本](../platform/tests/mr-v100/) 中。
