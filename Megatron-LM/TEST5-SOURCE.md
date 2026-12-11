# 昇腾测试五使用的 Megatron-LM 源码

本目录来自 DicardoX/Megatron-LM，固定上游提交为 `90cd925ed0842afd709b4bf63c56ee889f03323e`。原许可证保存在 [LICENSE](LICENSE)。[上游固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e) · [逐行补丁](../platform/patches/megatron-test5.patch)

| 路径 | 相对上游的源码改动 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 混合精度优化器按设备类型和 dtype 识别 CUDA、MLU、NPU 的 FP16、BF16 和 FP32 参数。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 梯度裁剪接受 NPU 上的 FP32 梯度，同时保留 CUDA 和 MLU 的判断。 |
| [megatron/core/tensor_parallel/random.py](megatron/core/tensor_parallel/random.py) | TorchNPU 可用时使用 `torch.npu.set_rng_state` 恢复 NPU 随机数生成器状态。 |

测试五在[回放脚本](../platform/tests/ascend910b3/replay.py)中为当前优化器固定 `loss_scale=1.0`，用 `ones_like` 提供对应的 `inv_scale`，并按 planner 给出的分层构建流水阶段。正式回放检查 FP32 主权重及对应 FP16 权重的抽样更新。数据集扩展在容器中按当前 Python ABI 重新编译。

上游重建命令及 Crius 选案修正见 [Crius 源码说明](../crius-torch/TEST5-SOURCE.md)。
