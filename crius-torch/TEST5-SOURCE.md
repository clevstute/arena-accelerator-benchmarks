# 天数测试五使用的 Crius 源码

本目录来自 DicardoX/crius-torch 的 `mlu_bench` 分支，基线提交为
`f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。该提交逐文件对应当时保存的上游源码包。
目录保留了上游的源码和 README。[上游分支](https://github.com/DicardoX/crius-torch/tree/mlu_bench)
[固定提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)

| 相对路径 | 相对上游的改动 |
| --- | --- |
| `scripts/bench_megatron.py` | 保留准备训练环境时补上的列并行、行并行线性层初始化。在 CoreX 使用 `cuda`，并在模型创建后调用测试脚本里的词表并行校验。 |
| `crius/train_backend/megatron/gpt_model.py` | 移除 Crius 对语言模型损失的重写，调用继承的 Megatron-LM 词表并行交叉熵。 |
| `crius/loader/model/shadow_loader.py` | 将模型迁移到目标设备时按参数及 buffer 的对象身份转换和重新绑定，保留共享参数关系。 |
| `scripts/bench_parallel_tuner.py` | 在 CoreX 使用 `cuda`。TP 前向规约从匹配 `contiguous` 改为匹配 `matmul`，TP 反向规约将 `skip_first_n` 从 4 改为 0，将 `interval` 从 4 改为 2。 |
| `crius/core/profiler.py` | 为两阶段且通信与计算不重叠的 1F1B 调度增加估时公式，计入首尾单向通信和中间双向通信。 |

这两处选型修正曾由通过测试时的脚本在运行时应用。这里将对应规则和公式放进源码。阶段探针采样、反向耗时替换和训练回放在 [天数测试脚本](../platform/tests/mr-v100/) 中。

## 从上游重建源码

天数真机复跑通过的测试源码提交为 `368e096111840aa12634e9b11c3bd0dc632fd510`。除了 Crius，上游 Megatron-LM 取自 DicardoX/Megatron-LM 的 `90cd925ed0842afd709b4bf63c56ee889f03323e`，带有两处从寒武纪工作树继承的源码改动。混合精度优化器按设备类型及 dtype 识别 CUDA、MLU 参数，梯度裁剪允许这两种设备上的 FP32 梯度。[Megatron-LM 固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e)

在能访问 GitHub 的机器上，新建工作目录，将这份文档另存为 `TEST5-SOURCE.md`，然后执行以下命令。两段补丁在本文最后。天数主机可以使用从该机器传过去的工作树。

```bash
git clone https://github.com/DicardoX/crius-torch.git crius-torch
git clone https://github.com/DicardoX/Megatron-LM.git Megatron-LM
git -C crius-torch checkout --detach f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505
git -C Megatron-LM checkout --detach 90cd925ed0842afd709b4bf63c56ee889f03323e

python3 - <<'PY'
from pathlib import Path

doc = Path("TEST5-SOURCE.md").read_text(encoding="utf-8")
patches = [part.split("\n```", 1)[0] + "\n" for part in doc.split("```diff\n")[1:]]
assert len(patches) == 2
Path("crius-test5.patch").write_text(patches[0], encoding="utf-8")
Path("megatron-test5.patch").write_text(patches[1], encoding="utf-8")
PY

git -C crius-torch apply --check ../crius-test5.patch
git -C Megatron-LM apply --check ../megatron-test5.patch
git -C crius-torch apply ../crius-test5.patch
git -C Megatron-LM apply ../megatron-test5.patch
```

`bench_megatron.py` 会在 `setup_model(model)` 前调用 `arena_mr_vocab_check.validate_training_model(model)`。自写测试脚本时，在 Python 导入路径放入同名模块并实现这个入口。先确认模型使用 Megatron-LM 的语言模型损失。TP2 下，用 `tensor_parallel.set_tensor_model_parallel_attributes` 为 Crius 的列并行权重及 bias 标记分区轴 0，为行并行权重标记分区轴 1，stride 均为 1。若已有标记，应校验一致。再用跨两个 rank 的小词表，把分片交叉熵和 logits 梯度与完整词表的 FP32 参考结果作对照。TP1 下，在最后一个流水阶段检查输出权重使用完整词表。[现有校验实现](../platform/scripts/arena_mr_vocab_check.py)

## 自行编写天数测试脚本

### 环境和负载

- 单机双 MR-V100，CoreX 5.0.0、PyTorch 2.10.0、Python 3.12。镜像为 `registry.iluvatar.com.cn:10443/release/pytorch:2.10.0-5.0.0_py3.12-corex.5.0.0-ubuntu24.04`。
- 容器使用 `/dev/iluvatar0`、`/dev/iluvatar1`、`/dev/itrctl`，暴露 `CUDA_VISIBLE_DEVICES=0,1`，双卡通信使用 NCCL。将宿主机 CoreX 的 `libcuda.so*`、`libixthunk.so*`、`libixml.so*` 驱动库挂进容器并加入 `LD_LIBRARY_PATH`。两套源码目录都加入 `PYTHONPATH`。
- 安装 `sentencepiece==0.2.1` 和 `pybind11==2.13.6`。在 `Megatron-LM/megatron/core/datasets` 用 `make` 编译 `helpers` 扩展。将当前 Python 的 `EXT_SUFFIX` 传给 `LIBEXT`，将 `python3 -m pybind11 --includes` 传给 `CPPFLAGS`。编译需要 `make`、`g++` 和匹配的 Python 头文件。
- 4 层 FP16 GPT，隐藏维度 4096，32 个注意力头，词表大小 50000，序列长度 256，global batch size 8，每步 4 个 micro-batch，每个 2 个样本。训练 seed 1234。比较 `tp2`（TP/PP/DP 为 `2/1/1`，每阶段层数 `[4]`）与 `pp2_auto`（`1/2/1`，`[3,1]`）。PP2 按流水 rank 绑定指定层数，从前面各阶段层数之和开始编号。
- 固定 `loss_scale=1.0`。对本次优化器的 `ConstantGradScaler`，用 `torch.ones_like(scaler.scale)` 返回 `inv_scale`。单步正确性检查应核对有限非零梯度、反缩放前后抽样梯度一致、FP32 主权重更新及向 FP16 权重回写。TP2 检查真实规约，PP2 检查真实收发。

### 采样、评分和独立回放

1. **基础采样。** 用 `CriusOfflineDataManager` 在目标机器上采集 FP16 GEMM、BMM、BAddBMM、LayerNorm、Dropout、MaskedFill 和 Softmax，按本测试的 micro-batch、序列长度和 TP 切分配置。通信记录使用单机双卡格式 `n1__gs2`。all-reduce 采样元素数为 `2, 512, 65536, 2097152, 16777216, 67108864, 204800000`，P2P 对 `2097152` 个 FP16 元素分别采单向发送、反向接收、双向交换。基础采样为 3 次预热、7 次计时。检查 TP2 对 `256 × 2 × 4096` 个 FP16 元素的 activation all-reduce，真实运行和评分图均应为每 rank 每步前向 32 次、反向 36 次。词表交叉熵的通信单独采样，对形状 `[256, 2]` 的 FP32 张量依次执行 MAX、SUM、SUM，预热 10 次、计时 50 次。每次取两 rank 较慢者，再取均值作为 TP2 每个 micro-batch 最后一阶段的前向附加成本。[采样和校验代码](../platform/scripts/arena-iluvatar-test5-4layer-vocab-cost.sh)
2. **阶段探针。** 分布局启动两个 rank，保留真实前后向计算和 TP 通信，冻结底层优化器权重更新。探测 PP2 时在本地模拟流水边界的接收张量，屏蔽真实流水收发与该探针的最终梯度归并，流水 P2P 仍由上一阶段的单独采样计入估时。用设备事件计量每个 micro-batch 的反向耗时。预热 2 步、计时 5 步。对每个阶段、每个 micro-batch 取参与 rank 的最大耗时，在一步的 4 个 micro-batch 上取均值，再取 5 步的中位数。[探针实现](../platform/tests/mr-v100/arena_mr_stage_probe.py)
3. **在正式回放前选型。** 图构建时使用未分片 logits 的交叉熵作为占位，真实训练时走 Megatron-LM 的词表并行损失。将探针结果写入 `CriusDistProfiler._model_e2e_pipeline_latency_with_oom_check` 的各阶段反向输入，保留图估算的前向输入、单独测得的 P2P 输入和 grad sync 输入。TP2 的词表通信加在前向。比较 `tp2` 和 `pp2_auto` 的前后向估时并保存选型和探针数据，再开始正式回放。
4. **独立训练验证。** 分别用两个布局从相同配置启动真实训练，使用真实通信并执行优化器更新。各预热 2 步、计时 5 步，两个 rank 各验证 7 次真实权重更新。每步对两个 rank 的耗时取最大值，再对 5 个计时步取均值。两布局均通过正确性检查，且 Arena 选中实测前后向耗时最短的布局时，`ranking_matches` 为 `true`。完整步耗时另行报告。

本次 Arena 选中 `tp2`。`tp2` 和 `pp2_auto` 的估算前后向为 481.09 ms 和 511.58 ms，实测为 492.35 ms 和 543.73 ms。[复跑日志结果](../platform/results/test5-mr-v100-368e096.json)

## Crius 源码补丁

```diff
diff --git a/scripts/bench_megatron.py b/scripts/bench_megatron.py
--- a/scripts/bench_megatron.py
+++ b/scripts/bench_megatron.py
@@ -112,6 +112,7 @@
 
     from crius.global_envs import global_configs
     from crius.train_backend.megatron.gpt_model import GPTModel
+    from crius.train_backend.megatron.layers import ColumnParallelLinear, RowParallelLinear
     from crius.train_backend.megatron.training.trainer import ModelType, Trainer
     from crius.train_backend.megatron.training.utils import (
         get_input_batch,
@@ -136,7 +137,7 @@
     seq_len = args.seq_len
     num_micro_batches = args.num_micro_batches
     dtype = torch.float16
-    device = "mlu"
+    device = "cuda"
     global_configs.training_backend = "megatron"
     global_configs.current_device = torch.device(device)
     global_configs.tensor_model_parallel_size = args.tp_degree
@@ -193,6 +194,20 @@
         vocab_size=args.vocab_size,
         device=device,
     )
+    if megatron_config.perform_initialization:
+        with torch.no_grad():
+            for layer in model.modules():
+                if isinstance(layer, ColumnParallelLinear):
+                    megatron_config.init_method(layer.weight)
+                elif isinstance(layer, RowParallelLinear):
+                    megatron_config.output_layer_init_method(layer.weight)
+                else:
+                    continue
+                if layer.bias is not None:
+                    torch.nn.init.zeros_(layer.bias)
+
+    from arena_mr_vocab_check import validate_training_model
+    validate_training_model(model)
     model = setup_model(model)
 
     train_data_iterator = get_train_data_iterator(
diff --git a/crius/train_backend/megatron/gpt_model.py b/crius/train_backend/megatron/gpt_model.py
--- a/crius/train_backend/megatron/gpt_model.py
+++ b/crius/train_backend/megatron/gpt_model.py
@@ -235,27 +235,3 @@
         elif self.post_process:
             return self.output_layer.weight
         return None
-
-    def compute_language_model_loss(self, labels: Tensor, logits: Tensor) -> Tensor:
-        """(Compilable) Computes the language model loss (Cross entropy across vocabulary)
-
-        Args:
-            labels (Tensor): The labels of dimension [batch size, seq length]
-            logits (Tensor): The final logits returned by the output layer of the transformer model
-
-        Returns:
-            Tensor: Loss tensor of dimensions [batch size, sequence_length]
-
-        TODO(chunyu): Support cross_entropy_loss_fusion (currently incompatible).
-        """
-
-        # [b s] => [s b]
-        labels = labels.transpose(0, 1).contiguous()
-        # [s, b, vocab] -> [s, vocab, b]
-        logits = logits.transpose(1, 2).contiguous()    
-        torch_loss_func = torch.nn.CrossEntropyLoss()
-        loss = torch_loss_func(logits, labels)
-
-        # [s b] => [b, s]
-        # loss = loss.transpose(0, 1).contiguous()
-        return loss        
diff --git a/crius/loader/model/shadow_loader.py b/crius/loader/model/shadow_loader.py
--- a/crius/loader/model/shadow_loader.py
+++ b/crius/loader/model/shadow_loader.py
@@ -38,7 +38,7 @@
             model = self.model_provider(**self.model_kwargs) if self.model_provider else None
             assert isinstance(model, nn.Module) or model is None
             if model:
-                model.to(self.device_str)
+                _arena_move_shadow_model(model, self.device_str)
             
             # Fake tensor check
             for param in model.parameters():
@@ -60,3 +60,34 @@
                 )
 
             return model
+
+
+def _arena_move_shadow_model(model, device):
+    import torch
+
+    # Stage the conversions before rebinding so tied parameters stay tied.
+    slots = [
+        (registry, name, tensor)
+        for module in model.modules()
+        for registry in (module._parameters, module._buffers)
+        for name, tensor in registry.items()
+        if tensor is not None
+    ]
+    replacements = {}
+    with torch.no_grad():
+        for _, _, tensor in slots:
+            key = id(tensor)
+            if key in replacements:
+                continue
+            moved = tensor.to(device=device)
+            if moved is not tensor and isinstance(tensor, torch.nn.Parameter):
+                moved = torch.nn.Parameter(moved, requires_grad=tensor.requires_grad)
+                if tensor.grad is not None:
+                    moved.grad = tensor.grad.to(device=device)
+                for name, value in vars(tensor).items():
+                    vars(moved).setdefault(name, value)
+            replacements[key] = moved
+    for registry, name, tensor in slots:
+        registry[name] = replacements[id(tensor)]
+    print(f"ARENA_SHADOW_MOVE device={device} unique_tensors={len(replacements)}", flush=True)
+    return model
diff --git a/scripts/bench_parallel_tuner.py b/scripts/bench_parallel_tuner.py
--- a/scripts/bench_parallel_tuner.py
+++ b/scripts/bench_parallel_tuner.py
@@ -134,9 +134,9 @@
     if device == "cpu":
         logger.warning(
             "Shape propagation currently hangs in CPU mode, or is probably extremely slow. "
-            "Using shadow model loader with an MLU fake device."
+            "Using the shadow model loader on CUDA."
         )
-        device = "mlu"
+        device = "cuda"
         global_configs.current_device = torch.device(device)
         global_configs.use_shadow_model_loader = True
 
@@ -154,7 +154,7 @@
     global_configs.comm_op_insert_rules = {
         "all_reduce:tp:forward": {
             "after_markers": ["self_attention_linear_proj_weight", "mlp_linear_fc2_weight"],
-            "after_nodes": ["contiguous"],
+            "after_nodes": ["matmul"],
             "interval": 1,
             "pass": "forward",
             "parallelism": "tp",
@@ -169,8 +169,8 @@
         "all_reduce:tp:backward": {
             "after_markers": [],
             "after_nodes": ["weight_grad"],
-            "skip_first_n": 4,
-            "interval": 4,
+            "skip_first_n": 0,
+            "interval": 2,
             "pass": "backward",
             "parallelism": "tp",
         },
diff --git a/crius/core/profiler.py b/crius/core/profiler.py
--- a/crius/core/profiler.py
+++ b/crius/core/profiler.py
@@ -552,6 +552,29 @@
 
             t_fw = np.max(fw_lats) * (num_microbatches - 1) + np.sum(fw_lats)
             return t_fw
+
+        if num_stages == 2 and len(p2p_latencies) == 1:
+            # Model the non-overlapping two-stage 1F1B exchange sequence.
+            # The first exchange is forward-only, the middle exchanges
+            # carry an activation and a gradient, and the last is backward-only.
+            f0, b0 = stage_latencies[0][:2]
+            f1, b1 = stage_latencies[1][:2]
+            send_activation, send_gradient, exchange = p2p_latencies[0][:3]
+            stage1_work = f1 + b1
+
+            latency = f0 + send_activation
+            if num_microbatches == 1:
+                latency += stage1_work
+            else:
+                # Stage 0 can do one extra forward before it needs gradient 0.
+                latency += max(f0, stage1_work) + exchange
+                latency += (num_microbatches - 2) * (max(f0 + b0, stage1_work) + exchange)
+                # After the final bidirectional exchange, stage 0 can do
+                # its penultimate backward while stage 1 handles the last batch.
+                latency += max(b0, stage1_work)
+
+            return latency + send_gradient + b0 + np.max(grad_sync_latencies)
+
         
         # We prepend all recv latencies to the corresponded stage latencies
         # Each send-recv pair of stage i and i + 1 is half-sharded for each.
```

## Megatron-LM 源码补丁

```diff
diff --git a/megatron/core/optimizer/optimizer.py b/megatron/core/optimizer/optimizer.py
--- a/megatron/core/optimizer/optimizer.py
+++ b/megatron/core/optimizer/optimizer.py
@@ -499,7 +499,9 @@
                 if param.requires_grad:
 
                     # float16 params:
-                    if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
+                    if param.device.type in ('cuda', 'mlu') and param.dtype in (
+                        torch.float16, torch.bfloat16
+                    ):
                         float16_params_this_group.append(param)
                         # Create a copy
                         main_param = param.detach().clone().float()
@@ -515,16 +517,13 @@
                         if param in self.optimizer.state:
                             self.optimizer.state[main_param] = self.optimizer.state.pop(param)
                     # fp32 params.
-                    elif param.type() == 'torch.cuda.FloatTensor':
+                    elif param.device.type in ('cuda', 'mlu') and param.dtype == torch.float32:
                         fp32_params_this_group.append(param)
                         param_group['params'][i] = param
 
                     else:
                         raise TypeError(
-                            'Wrapped parameters must be one of '
-                            'torch.cuda.FloatTensor,  '
-                            'torch.cuda.HalfTensor, or '
-                            'torch.cuda.BFloat16Tensor. '
+                            'Expected float16, bfloat16 or float32 parameters on CUDA or MLU. '
                             'Received {}'.format(param.type())
                         )
 
diff --git a/megatron/core/optimizer/clip_grads.py b/megatron/core/optimizer/clip_grads.py
--- a/megatron/core/optimizer/clip_grads.py
+++ b/megatron/core/optimizer/clip_grads.py
@@ -139,7 +139,7 @@
     grads = []
     for param in parameters:
         if param.grad is not None:
-            assert param.grad.type() == 'torch.cuda.FloatTensor'
+            assert param.grad.device.type in ('cuda', 'mlu') and param.grad.dtype == torch.float32
             grads.append(param.grad.detach())
 
     # Scale.
```
