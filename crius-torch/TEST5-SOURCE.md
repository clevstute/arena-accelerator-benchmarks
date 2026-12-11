# 摩尔线程 S3000 测试五使用的 Crius 源码

上游基线是 DicardoX/crius-torch 的 `mlu_bench` 提交 `f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。本目录从摩尔双卡测试的源码包重建，并按实测启用词表并行交叉熵和两项选型修正。相对固定上游的完整变更可用于独立重建。[上游提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505) · [源码补丁](../platform/patches/crius-test5.patch)

| 代码 | 主要改动 |
| --- | --- |
| [训练入口](scripts/bench_megatron.py)、[训练工具](crius/train_backend/megatron/training/utils.py)、[分布式初始化](crius/train_backend/megatron/utils.py) | 使用 MUSA 设备与随机数状态，初始化并标记行、列并行权重，分布式后端使用 Gloo。 |
| [GPT 模型](crius/train_backend/megatron/gpt_model.py) | 使用继承的 Megatron-LM 词表并行交叉熵。建图采用 CPU Shadow Model 和 FakeTensor，临时以完整词表的 FP32 交叉熵作为建图路径。 |
| [评分入口](scripts/bench_parallel_tuner.py) | 前向 TP 规约用原有权重标记匹配 `matmul`。反向 TP 规约保留 `weight_grad` 标记，将 `skip_first_n` 改为 0、`interval` 改为 2。 |
| [流水线估时](crius/core/profiler.py) | 为通信与计算不重叠的双阶段 1F1B 计入首尾单向通信、稳态双向交换和较慢阶段的耗时。 |

## 阶段探针与评分

1. 用目标机器采样 FP16 算子和通信。Gloo 的 FP16 规约在 CPU 以 FP32 求和，结果转回原精度再写回 MUSA 设备。TP2 词表交叉熵的 FP32 MAX、SUM、SUM 规约单独采样并计入前向估时。
2. 对 `TP2 [4]`、`PP2 [3,1]` 各运行两个 rank 做阶段探测。探针冻结权重，TP2 保留真实 TP 通信，PP2 使用本地合成流水边界输入单独测阶段耗时。每步每 rank 实测的 TP2 激活规约应为前向 32 次、反向 36 次。
3. 用设备事件采集各阶段反向耗时。每个 micro-batch 取参与该阶段的 rank 中较长的时间，求每步 4 个 micro-batch 的均值，再取 5 步中位数。该结果替换 Arena 各阶段的反向估时，前向仍使用图估时，流水边界使用之前采样的 P2P。保存两候选评分和选择后再分别回放。
4. 独立训练回放启用真实通信并验证各 rank 完成 7 次参数更新。比较前反向耗时排序，同时报告完整步与吞吐。[测试脚本](../platform/tests/s3000/)

## 从固定上游重建

在能访问 GitHub 的机器上，将本分支的两个补丁复制到新建的工作目录，再运行下面命令。运行测试时还需保留本分支的整个 `platform/` 目录，因为两个源码树使用其中的设备适配与测试入口。

```bash
git clone https://github.com/DicardoX/crius-torch.git crius-torch
git clone https://github.com/DicardoX/Megatron-LM.git Megatron-LM
git -C crius-torch checkout --detach f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505
git -C Megatron-LM checkout --detach 90cd925ed0842afd709b4bf63c56ee889f03323e
git -C crius-torch apply --check ../crius-test5.patch
git -C Megatron-LM apply --check ../megatron-test5.patch
git -C crius-torch apply ../crius-test5.patch
git -C Megatron-LM apply ../megatron-test5.patch
```
