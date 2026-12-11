# 摩尔线程 S3000 测试五使用的 Megatron-LM 源码

本目录来自 DicardoX/Megatron-LM，基线提交为
`90cd925ed0842afd709b4bf63c56ee889f03323e`。工作树来自摩尔双卡测试源码包，原许可证保存在 [LICENSE](LICENSE) 中。[上游仓库](https://github.com/DicardoX/Megatron-LM) · [固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)

| 相对路径 | 相对上游的改动 |
| --- | --- |
| `megatron/core/optimizer/optimizer.py` | 按本地 MUSA 设备与 dtype 识别 FP16、BF16 和 FP32 参数，在 MUSA 上创建溢出检查、标度和辅助张量。 |
| `megatron/core/optimizer/clip_grads.py` | 梯度裁剪检查本地 MUSA 上的 FP32 梯度，范数、溢出标记和零元素计数在 MUSA 上创建。 |
| `megatron/core/optimizer/grad_scaler.py` | 将 loss scale 参数和从 checkpoint 恢复的 scale 放到本地 MUSA 设备。 |
| `megatron/core/distributed/param_and_grad_buffer.py` | 参数和梯度缓冲区分配到本地 MUSA。DP 组只有一个 rank，且未启用梯度规约重叠或分布式优化器时，跳过该组的梯度同步。 |
| `megatron/core/tensor_parallel/random.py` | 用 MUSA 的随机数 API 处理种子、模型并行 RNG 跟踪及激活重算时的随机数状态。 |
| `megatron/core/pipeline_parallel/schedules.py` | 在本地 MUSA 设备创建各流水调度路径的 token 计数张量。 |
| `megatron/core/transformer/module.py` | 混合精度包装按 PyTorch 张量 dtype 判断 FP32、FP16 和 BF16。 |
| `megatron/core/utils.py` | 在 MUSA 上分配缓冲区和范数张量，设备事件、同步与硬件指标通过 MUSA 接口访问。 |

这些补丁使 Crius 和 Megatron-LM 能在同一 MUSA 设备上工作。固定 loss scale 1.0、PyTorch AdamW 和 Gloo CPU 中转由平台测试脚本接入。计时回放前，在当前容器按 Python ABI 编译 Megatron-LM 数据集扩展。[运行与回放脚本](../platform/tests/s3000/)

两套源码的逐行补丁、固定版本重建命令以及 TP2 和 PP2 的测试口径见 [独立复现说明](../crius-torch/TEST5-SOURCE.md)。
