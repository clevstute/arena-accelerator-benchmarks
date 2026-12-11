# 天数测试五使用的 Megatron-LM 源码

本目录来自 DicardoX/Megatron-LM，基线提交为
`90cd925ed0842afd709b4bf63c56ee889f03323e`。该提交逐文件对应当时保存的上游源码包。
原许可证保存在 [LICENSE](LICENSE) 中。[上游仓库](https://github.com/DicardoX/Megatron-LM)
[固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)

| 相对路径 | 相对上游的改动 |
| --- | --- |
| `megatron/core/optimizer/optimizer.py` | 混合精度优化器按设备类型及 dtype 识别 CUDA、MLU 上的 FP16、BF16 和 FP32 参数。 |
| `megatron/core/optimizer/clip_grads.py` | 梯度裁剪接受位于 CUDA 或 MLU 上的 FP32 梯度。 |

这两处是准备寒武纪训练环境时应用的源码补丁，天数复用了该工作树。天数阶段新增的固定 loss scale 及 inverse loss scale 的逻辑由训练回放脚本在运行时应用。数据集扩展在 CoreX 容器内为当前 Python 版本编译。

源码的逐行补丁和天数测试口径见 [独立复现说明](../crius-torch/TEST5-SOURCE.md)。
