# 寒武纪 MLU580 · Megatron-LM 训练适配

[平台首页](../README.md) · [运行测试](../platform/README.md) · [Crius 选型与源码重建](../crius-torch/TEST5-SOURCE.md)

本目录基于 [DicardoX/Megatron-LM 的 90cd925](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)。需要核对每一行修改时，查看 [Megatron-LM 补丁](../platform/patches/megatron-test5.patch)及[上游许可证](LICENSE)。

## 改动位置

| 文件 | 相对上游的修改 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 通过设备类型和 dtype 接受 MLU 上的 FP16、BF16 和 FP32 参数，支持 FP16 参数与其 FP32 主权重。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 允许对 MLU 上的 FP32 梯度做裁剪。 |

## 与平台脚本的分工

本分支通过 [stage_trial.py](../platform/tests/mlu580/stage_trial.py) 调用 Megatron 的词表并行交叉熵。两个进程在正式训练中分别检查优化器推进和参数变化。
