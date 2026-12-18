# 天数智芯 MR-V100 · Megatron-LM 训练适配

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Crius 选型与源码重建](../crius-torch/TEST5-SOURCE.md)

本目录基于 [DicardoX/Megatron-LM 的 90cd925](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)。需要核对每一行修改时，查看 [Megatron-LM 补丁](../platform/patches/megatron-test5.patch)及[上游许可证](LICENSE)。

## 改动位置

| 文件 | 相对上游的修改 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 混合精度优化器按设备类型及 dtype 识别 CUDA、MLU 上的 FP16、BF16 和 FP32 参数。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 梯度裁剪接受位于 CUDA 或 MLU 上的 FP32 梯度。 |

## 与平台脚本的分工

这两处改动沿用寒武纪工作树，天数通过 CoreX 使用 CUDA 接口。固定损失缩放、验证反缩放和检查权重更新的逻辑由[平台脚本](../platform/scripts/arena-iluvatar-test5-4layer-vocab-cost.sh)在运行时接入。
