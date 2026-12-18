# 昇腾 910B3 · Megatron-LM 训练适配

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Crius 选型与源码重建](../crius-torch/TEST5-SOURCE.md)

本目录基于 [DicardoX/Megatron-LM 的 90cd925](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)。需要核对每一行修改时，查看 [Megatron-LM 补丁](../platform/patches/megatron-test5.patch)及[上游许可证](LICENSE)。

## 改动位置

| 文件 | 相对上游的修改 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 混合精度优化器按设备类型和 dtype 识别 CUDA、MLU、NPU 的 FP16、BF16 和 FP32 参数。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 梯度裁剪接受 NPU 上的 FP32 梯度，同时保留 CUDA 和 MLU 的判断。 |
| [megatron/core/tensor_parallel/random.py](megatron/core/tensor_parallel/random.py) | TorchNPU 可用时使用 `torch.npu.set_rng_state` 恢复 NPU 随机数生成器状态。 |

## 与平台脚本的分工

[回放脚本](../platform/tests/ascend910b3/replay.py) 固定 `loss_scale=1.0`，用 `ones_like` 提供反缩放系数，并检查 FP32 主权重和 FP16 工作权重是否实际变化。
