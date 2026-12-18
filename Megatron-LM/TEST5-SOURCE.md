# 摩尔线程 MTT S3000 · Megatron-LM 训练适配

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Crius 选型与源码重建](../crius-torch/TEST5-SOURCE.md)

本目录基于 [DicardoX/Megatron-LM 的 90cd925](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)。需要核对每一行修改时，查看 [Megatron-LM 补丁](../platform/patches/megatron-test5.patch)及[上游许可证](LICENSE)。

## 改动位置

| 文件 | 相对上游的修改 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 按本地 MUSA 设备与 dtype 识别 FP16、BF16 和 FP32 参数，在 MUSA 上创建溢出检查、标度和辅助张量。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 梯度裁剪检查本地 MUSA 上的 FP32 梯度，范数、溢出标记和零元素计数在 MUSA 上创建。 |
| [megatron/core/optimizer/grad_scaler.py](megatron/core/optimizer/grad_scaler.py) | 将 loss scale 参数和从 checkpoint 恢复的 scale 放到本地 MUSA 设备。 |
| [megatron/core/distributed/param_and_grad_buffer.py](megatron/core/distributed/param_and_grad_buffer.py) | 参数和梯度缓冲区分配到本地 MUSA。DP 组只有一个 rank，且未启用梯度规约重叠或分布式优化器时，跳过该组的梯度同步。 |
| [megatron/core/tensor_parallel/random.py](megatron/core/tensor_parallel/random.py) | 用 MUSA 的随机数 API 处理种子、模型并行 RNG 跟踪及激活重算时的随机数状态。 |
| [megatron/core/pipeline_parallel/schedules.py](megatron/core/pipeline_parallel/schedules.py) | 在本地 MUSA 设备创建各流水调度路径的 token 计数张量。 |
| [megatron/core/transformer/module.py](megatron/core/transformer/module.py) | 混合精度包装按 PyTorch 张量 dtype 判断 FP32、FP16 和 BF16。 |
| [megatron/core/utils.py](megatron/core/utils.py) | 在 MUSA 上分配缓冲区和范数张量，设备事件、同步与硬件指标通过 MUSA 接口访问。 |

## 与平台脚本的分工

[训练回放](../platform/tests/s3000/benchmark.py) 固定 `loss_scale=1.0`，使用 PyTorch AdamW，关闭 `foreach` 和 `fused`。Gloo 的 CPU 中转逻辑在平台脚本里。容器按当前 Python ABI 编译数据集扩展。
