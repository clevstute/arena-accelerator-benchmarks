# 摩尔线程 S3000 测试五使用的 Megatron-LM

本目录从摩尔双卡测试的源码包恢复，原始基线是 DicardoX/Megatron-LM 提交 `90cd925ed0842afd709b4bf63c56ee889f03323e`。原许可证保存在 [LICENSE](LICENSE) 中。[固定上游提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e) · [源码补丁](../platform/patches/megatron-test5.patch)

| 代码 | 主要改动 |
| --- | --- |
| `megatron/core/optimizer/` | 混合精度参数、梯度裁剪和 loss scale 使用 MUSA 设备上的张量。 |
| `megatron/core/tensor_parallel/random.py` | 使用 MUSA 随机数状态。 |
| `megatron/core/distributed/param_and_grad_buffer.py` | 在 MUSA 上分配参数及梯度缓冲区。 |
| `megatron/core/pipeline_parallel/schedules.py`、`megatron/core/transformer/module.py`、`megatron/core/utils.py` | 将训练路径上的设备选择、同步和张量创建适配到 MUSA。 |

训练入口使用固定 loss scale 1.0 和 PyTorch AdamW。数据集扩展在当前容器按 Python ABI 编译。设备适配、Gloo 中转和实际权重更新校验在 [摩尔测试目录](../platform/tests/s3000/) 中。完整重建步骤见 [Crius 源码说明](../crius-torch/TEST5-SOURCE.md)。
