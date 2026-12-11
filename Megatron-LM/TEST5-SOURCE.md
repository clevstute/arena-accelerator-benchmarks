# 寒武纪测试五使用的 Megatron-LM 源码

本目录来自 `DicardoX/Megatron-LM` 的固定提交 `90cd925ed0842afd709b4bf63c56ee889f03323e`，Megatron Core 版本为 `0.9.0rc0`。[上游固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e) · [逐行补丁](../platform/patches/megatron-test5.patch)

| 改动位置 | 用途 |
| --- | --- |
| [megatron/core/optimizer/optimizer.py](megatron/core/optimizer/optimizer.py) | 通过设备类型和 dtype 接受 MLU 上的 FP16、BF16 和 FP32 参数，支持 FP16 参数与其 FP32 主权重。 |
| [megatron/core/optimizer/clip_grads.py](megatron/core/optimizer/clip_grads.py) | 允许对 MLU 上的 FP32 梯度做裁剪。 |

上述两项来自原 MLU 训练环境已验证的优化器补丁。阶段探针和训练回放通过现有 Megatron 接口执行 TP2 的词表并行交叉熵，回放核对抽样的全词表参考 loss 和各 rank 的有效优化器更新。[执行说明](../README.md)
