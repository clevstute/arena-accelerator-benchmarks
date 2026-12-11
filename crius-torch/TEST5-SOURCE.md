# 摩尔线程 S3000 测试五使用的 Crius 源码

本目录来自 DicardoX/crius-torch 的 `mlu_bench` 分支，基线提交为
`f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505`。摩尔工作树从双卡测试源码包重建。下表逐文件列出与固定上游的差异，目录保留上游 README。[上游分支](https://github.com/DicardoX/crius-torch/tree/mlu_bench) · [固定提交](https://github.com/DicardoX/crius-torch/tree/f2a2aedeb9dd8e8be8aae073b5c7004a4aab7505)

| 相对路径 | 相对上游的改动 |
| --- | --- |
| `scripts/bench_megatron.py` | 使用当前 rank 的 MUSA 设备，设置模型并行随机数种子。初始化列并行和行并行线性层，分别标记分片轴 0 和 1，列并行 bias 也标记为轴 0。开启训练步计时。 |
| `crius/train_backend/megatron/gpt_model.py` | 移除 Crius 对语言模型损失的重写，训练使用继承的 Megatron-LM 词表并行交叉熵。 |
| `crius/train_backend/megatron/attention.py` | 注意力 dropout 使用 Megatron 的模型并行随机数跟踪器。 |
| `crius/train_backend/megatron/layers.py` | 张量并行规约前整理连续布局，再通过 `torch.distributed.all_reduce` 调用规约。 |
| `crius/train_backend/megatron/utils.py` | 设置本地 MUSA 设备，使用 Gloo 初始化实际训练进程组。 |
| `crius/train_backend/megatron/training/p2p_communication.py` | 在 MUSA 上创建流水接收张量和形状张量，按现有批量通信路径同步本地设备。 |
| `crius/train_backend/megatron/training/schedules.py` | 流水调度中的 token 计数及接收缓冲区按本地 MUSA 设备创建。 |
| `crius/train_backend/megatron/training/trainer.py` | 使用 MUSA 同步与溢出检查张量。 |
| `crius/train_backend/megatron/training/utils.py` | 模型、输入和广播缓冲区使用 MUSA。用 MUSA 事件和同步实现训练计时。 |
| `scripts/bench_parallel_tuner.py` | 用 CPU Shadow Model 建图。TP 前向在原有两个权重标记下匹配 `matmul`，反向将 `skip_first_n` 从 4 改为 0、`interval` 从 4 改为 2。 |
| `crius/core/profiler.py` | 为通信与计算不重叠的双阶段 1F1B 增加估时公式，区分首尾单向通信和中间双向通信，按各阶段工作时间计算等待。 |

TP 规约建图和两阶段 1F1B 公式曾由真机测试脚本在运行时应用。本分支将这两项修正写入源码。阶段探针采样、反向耗时替换和训练回放在 [摩尔测试脚本](../platform/tests/s3000/) 中。[真机使用的 v2 脚本](../platform/history/arena-s3000-test5-stage-probe-selection-v2.sh)

## 从上游重建源码

[摩尔源码交付快照](https://github.com/clevstute/arena-accelerator-benchmarks/tree/66bcad4cab62e1aceb6ae367f3daf34d91df3133)对应下文两份补丁。Megatron-LM 固定在 DicardoX/Megatron-LM 提交 `90cd925ed0842afd709b4bf63c56ee889f03323e`，补丁包含 MUSA 混合精度优化器、梯度裁剪、梯度缓冲区和随机数状态适配。该快照按 2026 年 12 月 7 日真机测试使用的源码包与运行时变更整理，分支入口已经过本地校验，仍待真机复跑。[Megatron-LM 固定提交](https://github.com/DicardoX/Megatron-LM/tree/90cd925ed0842afd709b4bf63c56ee889f03323e) · [源码校验值](../platform/results/source-sha256.json)

在能访问 GitHub 的机器上新建工作目录，将本文件保存为 `TEST5-SOURCE.md` 后运行下面命令。最后三行取出同一快照的 `platform/`，以便直接使用已有测试入口。摩尔主机可使用从联网机器传过去的目录。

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

git init benchmark-reference
git -C benchmark-reference fetch --depth=1 https://github.com/clevstute/arena-accelerator-benchmarks.git 66bcad4cab62e1aceb6ae367f3daf34d91df3133
git -C benchmark-reference archive FETCH_HEAD platform | tar -xf -
```

自己编写运行脚本时，把 `arena_s3000_device.py` 放进 `PYTHONPATH`。它将 `LOCAL_RANK` 绑定到对应的 `musa:<rank>`，并为两套源码提供 `DEVICE` 和 `accelerator`。实际训练前安装 `configure_host_staged_collectives()` 对 Gloo 规约、广播的 CPU 中转，PP2 回放另装 `host_staged_p2p()`。训练入口已初始化行并行和列并行权重并标记分片轴。回放应检查权重分片、损失有限和参数更新。[设备适配](../platform/tests/s3000/arena_s3000_device.py) · [Gloo 规约与广播](../platform/tests/s3000/run_arena_s3000.py) · [回放入口](../platform/tests/s3000/benchmark.py)

## 自行编写摩尔测试脚本

### 环境和负载

- 实测宿主机为 `a100-03`，x86-64 Ubuntu 20.04.6，内核 5.15.0-125-generic，两张 MTT S3000 各 32 GiB。训练使用 Ubuntu 22.04 Docker 容器、MUSA SDK 4.3.0（CC 2.1）、muDNN 3.1.0、Python 3.10、源码构建的 PyTorch 2.5.0 和 torch_musa 2.5.0。
- 启用两张卡的设备访问与匹配的驱动库，实测容器名为 `arena-s3000-torch`。虚拟环境在容器内 `/opt/arena-s3000-build/source-2.5.0/venv`，SDK 在该目录的 `sdk/`。把 SDK 的 `bin` 加入 `PATH`，把容器中的驱动库目录和 SDK 的 `lib` 加入 `LD_LIBRARY_PATH`。将 `platform/tests/s3000` 与两套源码加入 `PYTHONPATH`。[容器内环境配置](../platform/tests/s3000/in-container.sh)
- 在容器安装 `sentencepiece`、`pybind11`、`psutil`，用当前 Python 的 `EXT_SUFFIX` 作为 `LIBEXT`、`python -m pybind11 --includes` 作为 `CPPFLAGS`，在 `Megatron-LM/megatron/core/datasets` 运行 `make` 编译 helpers。编译需要 `make`、`g++` 和匹配的 Python 头文件。
- 使用 4 层 FP16 GPT、MockGPTDataset、隐藏维度 4096、32 个注意力头、词表大小 50000、序列长度 256、全局 batch size 8。每步 4 个 micro-batch，每个 2 个样本，seed 为 1234。候选为 `tp2`（TP/PP/DP 为 `2/1/1`，层数 `[4]`）与 `pp2_auto`（`1/2/1`，层数 `[3,1]`）。PP2 的 rank 0 运行第 1 至 3 层，rank 1 运行第 4 层。
- 实际训练用两 rank，Gloo 走本机回环并在 CPU 上中转设备张量。FP16 和 BF16 激活规约在 CPU 转成 FP32 后执行，再按原 dtype 写回。PP2 在同步的 `batch_isend_irecv` 中传输 CPU 缓冲区数据并写回接收设备。优化器使用固定 `loss_scale=1.0` 的 Megatron 混合精度包装及 PyTorch AdamW，关闭 AdamW 的 `foreach` 和 `fused` 路径。[训练与回放代码](../platform/tests/s3000/benchmark.py)

### 采样、评分和独立回放

1. **基础采样。** 用 `CriusOfflineDataManager` 在 S3000 上采集 FP16 GEMM、BMM、BAddBMM、LayerNorm、Dropout、MaskedFill 和 Softmax。双卡通信记录使用 `n1__gs2`。all-reduce 采样元素数为 `2, 512, 65536, 2097152, 16777216, 67108864, 204800000`。P2P 对 `2097152` 个 FP16 元素分别采正向发送、反向发送和双向交换。基础采样预热 3 次、计时 7 次。词表通信对形状 `[256, 2]` 的 FP32 张量依次执行 MAX、SUM、SUM，预热 10 次、计时 50 次，每个样本取较慢 rank 后求均值。[基础采样](../platform/tests/s3000/profile_workload.py) · [词表采样](../platform/tests/s3000/measure_vocab_communication.py)
2. **阶段探针。** 为两个布局分别启动两 rank，冻结底层优化器更新并检查抽样权重相同。TP2 保留真实 TP 通信，每 rank 每步核对 `256 × 2 × 4096` 激活张量的前向 32 次和反向 36 次 all-reduce。PP2 用本地合成的接收张量驱动两个流水段，关闭该探针的最终梯度归并，并校验同步收发顺序。用 MUSA 事件计量 micro-batch 前后向，预热 2 步、计时 5 步。取参与同一阶段各 rank 的最大反向耗时，按 4 个 micro-batch 求步均值，再取 5 步中位数。[阶段探针和采样归约](../platform/tests/s3000/stage_trial.py)
3. **在正式回放前选型。** 单进程 CPU Shadow Model 用完整词表的 FP32 交叉熵和 FakeTensor 形状传播建图，真实训练采用词表并行损失。以阶段探针值替换 `CriusDistProfiler._model_e2e_pipeline_latency_with_oom_check` 的反向输入，保留图估算的前向耗时和基础 P2P 数据。将词表通信成本加到 TP2 每个 micro-batch 最后一阶段的前向。评分图的 TP2 激活规约计数也必须为每 rank 每步正向 32、反向 36。先保存 `stage-probe-prices.json`、数据 SHA-256 与 `stage-probe-selection.json`，再开始独立训练。[建图与词表叠加](../platform/tests/s3000/tune.py) · [评分与记录](../platform/tests/s3000/stage_trial.py)
4. **独立训练验证。** 两种布局分别按相同训练参数和 seed 启动，启用真实通信和参数更新。每个 rank 校验七步都推进了优化器进度，且抽样的 FP16 投影权重在每步发生变化。最后阶段校验每个 micro-batch 的 loss 有限，TP2 两 rank 还对齐 loss。预热 2 步、计时 5 步。每步取两 rank 中较大的耗时，再对 5 步取均值。核对 Arena 所选布局与实测前反向最快的布局，完整步和吞吐单独记录。[校验与计时](../platform/tests/s3000/benchmark.py)

2026 年 12 月 7 日，Arena 在独立回放之前选中 `pp2_auto`。TP2 和 PP2 的预测前反向分别为 1880.56 ms 和 1511.24 ms，实测分别为 1984.33 ms 和 1475.64 ms。`ranking_matches` 为 `true`。[控制台结果](../platform/results/test5-s3000-stage-probe-v2.json)

## Crius 源码补丁

```diff
diff --git a/crius/core/profiler.py b/crius/core/profiler.py
index 2128a0d..0abafc2 100644
--- a/crius/core/profiler.py
+++ b/crius/core/profiler.py
@@ -552,6 +552,29 @@ class CriusDistProfiler:
 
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
diff --git a/crius/train_backend/megatron/attention.py b/crius/train_backend/megatron/attention.py
index 5c66550..a1340e4 100644
--- a/crius/train_backend/megatron/attention.py
+++ b/crius/train_backend/megatron/attention.py
@@ -339,9 +339,8 @@ class DotProductAttention(MegatronModule):
         # seem a bit unusual, but is taken from the original Transformer paper.
 
         if not self.config.sequence_parallel:
-            # with tensor_parallel.random.get_cuda_rng_tracker().fork():
-            # NOTE: We give up rng tracker (necessary for tensor correctness) for compilation
-            attention_probs = self.attention_dropout(attention_probs)
+            with tensor_parallel.get_cuda_rng_tracker().fork():
+                attention_probs = self.attention_dropout(attention_probs)
         else:
             attention_probs = self.attention_dropout(attention_probs)
 
diff --git a/crius/train_backend/megatron/gpt_model.py b/crius/train_backend/megatron/gpt_model.py
index d70dd01..3e3bb4e 100644
--- a/crius/train_backend/megatron/gpt_model.py
+++ b/crius/train_backend/megatron/gpt_model.py
@@ -235,27 +235,3 @@ class GPTModel(LanguageModule):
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
diff --git a/crius/train_backend/megatron/layers.py b/crius/train_backend/megatron/layers.py
index aacf698..c738c78 100644
--- a/crius/train_backend/megatron/layers.py
+++ b/crius/train_backend/megatron/layers.py
@@ -308,5 +308,6 @@ def _reduce(input_):
         return input_
 
     # All-reduce.
-    torch.distributed.all_reduce(input_.contiguous(), group=group)
+    input_ = input_.contiguous()
+    torch.distributed.all_reduce(input_, group=group)
     return input_
diff --git a/crius/train_backend/megatron/training/p2p_communication.py b/crius/train_backend/megatron/training/p2p_communication.py
index fb2e4e7..42f2c68 100644
--- a/crius/train_backend/megatron/training/p2p_communication.py
+++ b/crius/train_backend/megatron/training/p2p_communication.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 #!/usr/bin/env python3
 # -*- coding:utf-8 -*-
 # Author: Chunyu Xue
@@ -49,19 +50,19 @@ def _communicate_shapes(tensor_send_next, tensor_send_prev, recv_prev, recv_next
     send_next_shape_tensor = None
     if recv_prev:
         recv_prev_shape_tensor = torch.empty(
-            (3), device=torch.cuda.current_device(), dtype=torch.int64
+            (3), device=DEVICE, dtype=torch.int64
         )
     if recv_next:
         recv_next_shape_tensor = torch.empty(
-            (3), device=torch.cuda.current_device(), dtype=torch.int64
+            (3), device=DEVICE, dtype=torch.int64
         )
     if tensor_send_prev is not None:
         send_prev_shape_tensor = torch.tensor(
-            tensor_send_prev.size(), device=torch.cuda.current_device(), dtype=torch.int64
+            tensor_send_prev.size(), device=DEVICE, dtype=torch.int64
         )
     if tensor_send_next is not None:
         send_next_shape_tensor = torch.tensor(
-            tensor_send_next.size(), device=torch.cuda.current_device(), dtype=torch.int64
+            tensor_send_next.size(), device=DEVICE, dtype=torch.int64
         )
 
     if config.use_ring_exchange_p2p:
@@ -109,7 +110,7 @@ def _communicate_shapes(tensor_send_next, tensor_send_prev, recv_prev, recv_next
 
         # To protect against race condition when using batch_isend_irecv().
         # should take this out once the bug with batch_isend_irecv is resolved.
-        torch.cuda.synchronize()
+        accelerator.synchronize()
 
     recv_prev_shape = [0, 0, 0]
     if recv_prev_shape_tensor is not None:
@@ -292,7 +293,7 @@ def _communicate(
         return torch.empty(
             recv_prev_shape,
             requires_grad=True,
-            device=torch.cuda.current_device(),
+            device=DEVICE,
             dtype=config.pipeline_dtype,
         )
 
@@ -300,7 +301,7 @@ def _communicate(
         return torch.empty(
             recv_next_shape,
             requires_grad=True,
-            device=torch.cuda.current_device(),
+            device=DEVICE,
             dtype=config.pipeline_dtype,
         )
 
@@ -390,7 +391,7 @@ def _communicate(
     if config.batch_p2p_comm and config.batch_p2p_sync:
         # To protect against race condition when using batch_isend_irecv().
         # User should assert that we have a modern enough PyTorch to not need this
-        torch.cuda.synchronize()
+        accelerator.synchronize()
 
     def _handle_tensor_list(x):
         """This basically handles all the cases that we expect to see. Either the list None,
diff --git a/crius/train_backend/megatron/training/schedules.py b/crius/train_backend/megatron/training/schedules.py
index dcf0d00..4c932bb 100644
--- a/crius/train_backend/megatron/training/schedules.py
+++ b/crius/train_backend/megatron/training/schedules.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 #!/usr/bin/env python3
 # -*- coding:utf-8 -*-
 # Author: Chunyu Xue
@@ -141,7 +142,7 @@ def forward_backward_pipelining_without_interleaving(
     # Input, output tensors only need to be saved when doing backward passes
     input_tensors = None
     output_tensors = None
-    total_num_tokens = torch.tensor(0, dtype=torch.int).cuda()
+    total_num_tokens = torch.tensor(0, dtype=torch.int).to(DEVICE)
 
     if not forward_only:
         input_tensors = []
@@ -356,7 +357,7 @@ def recv_forward(tensor_shapes, config):
                 input_tensor_ = torch.empty(
                     tensor_shape,
                     requires_grad=True,
-                    device=torch.cuda.current_device(),
+                    device=DEVICE,
                     dtype=config.pipeline_dtype,
                 )
                 input_tensors.append(input_tensor_)
@@ -402,7 +403,7 @@ def recv_backward(tensor_shapes, config):
                 input_tensor_ = torch.empty(
                     tensor_shape,
                     requires_grad=True,
-                    device=torch.cuda.current_device(),
+                    device=DEVICE,
                     dtype=config.pipeline_dtype,
                 )
                 output_tensor_grads.append(input_tensor_)
@@ -479,7 +480,7 @@ def send_forward_recv_backward(output_tensors, tensor_shapes, config):
                 input_tensor_ = torch.empty(
                     tensor_shape,
                     requires_grad=True,
-                    device=torch.cuda.current_device(),
+                    device=DEVICE,
                     dtype=config.pipeline_dtype,
                 )
                 output_tensor_grads.append(input_tensor_)
@@ -530,7 +531,7 @@ def send_backward_recv_forward(input_tensor_grads, tensor_shapes, config):
                 input_tensor_ = torch.empty(
                     tensor_shape,
                     requires_grad=True,
-                    device=torch.cuda.current_device(),
+                    device=DEVICE,
                     dtype=config.pipeline_dtype,
                 )
                 input_tensors.append(input_tensor_)
diff --git a/crius/train_backend/megatron/training/trainer.py b/crius/train_backend/megatron/training/trainer.py
index 45c4e17..a56e4b3 100644
--- a/crius/train_backend/megatron/training/trainer.py
+++ b/crius/train_backend/megatron/training/trainer.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 #!/usr/bin/env python3
 # -*- coding:utf-8 -*-
 # Author: Chunyu Xue
@@ -176,7 +177,7 @@ class Trainer:
             )
             self.opt_param_scheduler.step(increment=increment)
         
-        torch.cuda.synchronize()
+        accelerator.synchronize()
         torch.distributed.barrier()
         return (tr_loss, ) if last_stage else (None, )
 
@@ -277,7 +278,7 @@ class Trainer:
                 if param.grad is not None:
                     main_grads.append(param.grad.data)
 
-        found_inf = torch.tensor([0.0], dtype=torch.float, device='cuda')
+        found_inf = torch.tensor([0.0], dtype=torch.float, device=DEVICE)
         torch._amp_foreach_non_finite_check_and_unscale_(
             main_grads, found_inf, self.optimizer.grad_scaler.inv_scale,
         )
diff --git a/crius/train_backend/megatron/training/utils.py b/crius/train_backend/megatron/training/utils.py
index a8933fc..99157cb 100644
--- a/crius/train_backend/megatron/training/utils.py
+++ b/crius/train_backend/megatron/training/utils.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 #!/usr/bin/env python3
 # -*- coding:utf-8 -*-
 # Author: Chunyu Xue
@@ -54,7 +55,7 @@ def setup_model(model: MegatronModule, wrap_with_ddp: bool = True) -> List[Megat
     
     # GPU allocation
     for model_module in model:
-        model_module.cuda(torch.cuda.current_device())
+        model_module.to(DEVICE)
 
     # FP16 conversion
     if (
@@ -63,7 +64,7 @@ def setup_model(model: MegatronModule, wrap_with_ddp: bool = True) -> List[Megat
     ):
         model = [Float16Module(megatron_config, model_module) for model_module in model]
         # Empty CUDA cache released by FP16 conversion
-        torch.cuda.empty_cache()
+        accelerator.empty_cache()
 
     if wrap_with_ddp:
         ddp_config = DistributedDataParallelConfig(
@@ -359,12 +360,12 @@ def get_batch_on_this_tp_rank(
 
         # Construct batch
         batch = {
-            "tokens": data["tokens"].cuda(non_blocking = True),
-            "labels": data["labels"].cuda(non_blocking = True),
-            "loss_mask": data["loss_mask"].cuda(non_blocking = True),
+            "tokens": data["tokens"].to(DEVICE, non_blocking = True),
+            "labels": data["labels"].to(DEVICE, non_blocking = True),
+            "loss_mask": data["loss_mask"].to(DEVICE, non_blocking = True),
             "attention_mask": None if "attention_mask" not in data \
-                else data["attention_mask"].cuda(non_blocking = True),
-            "position_ids": data["position_ids"].cuda(non_blocking = True)
+                else data["attention_mask"].to(DEVICE, non_blocking = True),
+            "position_ids": data["position_ids"].to(DEVICE, non_blocking = True)
         }
 
         # Broadcast data to other ranks
@@ -392,19 +393,19 @@ def get_batch_on_this_tp_rank(
         # Other ranks within tensor parallel
         # Placeholders
         tokens = torch.empty(
-            (micro_batch_size, seq_len), dtype=torch.int64, device=torch.cuda.current_device(),
+            (micro_batch_size, seq_len), dtype=torch.int64, device=DEVICE,
         )
         labels = torch.empty(
-            (micro_batch_size, seq_len), dtype=torch.int64, device=torch.cuda.current_device(),
+            (micro_batch_size, seq_len), dtype=torch.int64, device=DEVICE,
         )
         loss_mask = torch.empty(
-            (micro_batch_size, seq_len), dtype=torch.float32, device=torch.cuda.current_device(),
+            (micro_batch_size, seq_len), dtype=torch.float32, device=DEVICE,
         )
         position_ids = torch.empty(
-            (micro_batch_size, seq_len), dtype=torch.int64, device=torch.cuda.current_device(),
+            (micro_batch_size, seq_len), dtype=torch.int64, device=DEVICE,
         )
         attention_mask=torch.empty(
-            (micro_batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=torch.cuda.current_device(),
+            (micro_batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=DEVICE,
         ) if create_attention_mask_in_dataloader else None
 
         # Receive data from rank 0
@@ -498,10 +499,10 @@ class TimeRecord:
     elapsed: float = None
     """ Elapsed time of the operation. """
 
-    start_event: torch.cuda.Event = None
+    start_event: accelerator.Event = None
     """ CUDA event to start the timing. """
 
-    stop_event: torch.cuda.Event = None
+    stop_event: accelerator.Event = None
     """ CUDA event to stop the timing. """
 
     def __post_init__(self):
@@ -529,7 +530,7 @@ class Timer:
             # Synchronize all ranks
             torch.distributed.barrier(group=self._barrier_group)
         # Synchronize local cuda events
-        torch.cuda.synchronize()
+        accelerator.synchronize()
 
     def start(self, opcode: str, use_cuda_event: bool = False, barrier: bool = False):
         """ Start a timer operation. 
@@ -539,7 +540,7 @@ class Timer:
         
         Args:
             opcode: The opcode as the identification of the operation to be timed.
-            use_cuda_event: Use `torch.cuda.Event()` to record the elapsed time of a GPU computation.
+            use_cuda_event: Use `accelerator.Event()` to record the elapsed time of a GPU computation.
                              Compared to `barrier` option, this can measure the time cost of a GPU computation
                              more precisely.
             barrier: Use `torch.distributed.barrier()` to synchronize all ranks in the barrier group.
@@ -561,8 +562,8 @@ class Timer:
             # This directly measures the execution time of all kernels from the target operation
             time_record = TimeRecord(
                 opcode=opcode,
-                start_event=torch.cuda.Event(enable_timing=True),
-                stop_event=torch.cuda.Event(enable_timing=True),
+                start_event=accelerator.Event(enable_timing=True),
+                stop_event=accelerator.Event(enable_timing=True),
             )
             time_record.start_event.record()
         else:
@@ -590,7 +591,7 @@ class Timer:
 
         if use_cuda_event:
             # Use CUDA event to measure time cost
-            assert isinstance(self._records[opcode][-1].stop_event, torch.cuda.Event), \
+            assert isinstance(self._records[opcode][-1].stop_event, accelerator.Event), \
                 f"The CUDA event to stop timing is not set on the last started record: " + \
                 f"{self._records[opcode][-1].stop_event.__class__}"
             
@@ -599,7 +600,7 @@ class Timer:
             # Otherwise, the following error may occur:
             # `RuntimeError: CUDA error: device not ready. CUDA kernel errors might be asynchronously 
             # reported at some other API call, so the stacktrace below might be incorrect`.
-            torch.cuda.synchronize()
+            accelerator.synchronize()
             # Get elapsed time
             self._records[opcode][-1].elapsed = self._records[opcode][-1].start_event.elapsed_time(
                 end_event=self._records[opcode][-1].stop_event,
diff --git a/crius/train_backend/megatron/utils.py b/crius/train_backend/megatron/utils.py
index f1f923f..53d1938 100644
--- a/crius/train_backend/megatron/utils.py
+++ b/crius/train_backend/megatron/utils.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 #!/usr/bin/env python3
 # -*- coding:utf-8 -*-
 # Author: Chunyu Xue
@@ -84,16 +85,15 @@ def initialize_distributed(
     """
 
     torchrun_world_size = int(os.environ['WORLD_SIZE'])
-    num_available_gpus = torch.cuda.device_count()
+    num_available_gpus = accelerator.device_count()
     # if torchrun_world_size != num_available_gpus:
     #     logger.warning(f"=========> The number of GPUs available ({num_available_gpus}) does not match the WORLD_SIZE ({torchrun_world_size}).")
 
     # Torch setup for distributed training
     local_rank = int(os.environ['LOCAL_RANK'])
-    device_id = torch.device(f'cuda:{local_rank}')
     global_rank = int(os.environ['RANK'])
-    torch.cuda.set_device(local_rank)
-    torch.distributed.init_process_group(world_size=torchrun_world_size, rank=global_rank, backend="nccl")
+    accelerator.set_device(DEVICE)
+    torch.distributed.init_process_group(world_size=torchrun_world_size, rank=global_rank, backend="gloo")
 
     # Megatron core distributed training initialization
     parallel_state.initialize_model_parallel(
@@ -184,7 +184,7 @@ class CPUCompatibleGlobalMemoryBuffer:
                 self.buffer[(name, dtype)] = torch.empty(
                     required_len,
                     dtype=dtype,
-                    # device=torch.cuda.current_device(),
+                    # device=DEVICE,
                     device=global_configs.current_device,
                     requires_grad=False,
                 )
diff --git a/scripts/bench_megatron.py b/scripts/bench_megatron.py
index 4d01eab..e884501 100644
--- a/scripts/bench_megatron.py
+++ b/scripts/bench_megatron.py
@@ -103,15 +103,16 @@ def main() -> int:
     import torch
     from torch import nn
 
-    enable_mlu_backend()
+    from arena_s3000_device import DEVICE
 
-    from megatron.core import mpu
-    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
+    from megatron.core import mpu, tensor_parallel
+    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker, model_parallel_cuda_manual_seed
     from megatron.core.transformer.transformer_config import TransformerConfig
     from megatron.core.utils import get_attr_wrapped_model
 
     from crius.global_envs import global_configs
     from crius.train_backend.megatron.gpt_model import GPTModel
+    from crius.train_backend.megatron.layers import ColumnParallelLinear, RowParallelLinear
     from crius.train_backend.megatron.training.trainer import ModelType, Trainer
     from crius.train_backend.megatron.training.utils import (
         get_input_batch,
@@ -136,7 +137,7 @@ def main() -> int:
     seq_len = args.seq_len
     num_micro_batches = args.num_micro_batches
     dtype = torch.float16
-    device = "mlu"
+    device = DEVICE
     global_configs.training_backend = "megatron"
     global_configs.current_device = torch.device(device)
     global_configs.tensor_model_parallel_size = args.tp_degree
@@ -193,6 +194,23 @@ def main() -> int:
         vocab_size=args.vocab_size,
         device=device,
     )
+    if megatron_config.perform_initialization:
+        with torch.no_grad():
+            for layer in model.modules():
+                if isinstance(layer, ColumnParallelLinear):
+                    with get_cuda_rng_tracker().fork():
+                        megatron_config.init_method(layer.weight)
+                    tensor_parallel.set_tensor_model_parallel_attributes(layer.weight, True, 0, 1)
+                    if layer.bias is not None:
+                        tensor_parallel.set_tensor_model_parallel_attributes(layer.bias, True, 0, 1)
+                elif isinstance(layer, RowParallelLinear):
+                    with get_cuda_rng_tracker().fork():
+                        megatron_config.output_layer_init_method(layer.weight)
+                    tensor_parallel.set_tensor_model_parallel_attributes(layer.weight, True, 1, 1)
+                else:
+                    continue
+                if layer.bias is not None:
+                    torch.nn.init.zeros_(layer.bias)
     model = setup_model(model)
 
     train_data_iterator = get_train_data_iterator(
@@ -241,7 +259,7 @@ def main() -> int:
         pytorch_profiler_dp_ranks=[0],
         pytorch_profiler_tp_ranks=[0],
     )
-    trainer.train(metric_types=["e2e_iter_time", "mfu"])
+    trainer.train(metric_types=["train_step"])
     return 0
 
 
diff --git a/scripts/bench_parallel_tuner.py b/scripts/bench_parallel_tuner.py
index c51aa5a..1d982f7 100644
--- a/scripts/bench_parallel_tuner.py
+++ b/scripts/bench_parallel_tuner.py
@@ -5,14 +5,6 @@ import argparse
 from typing import Any
 
 
-def enable_mlu_backend() -> None:
-    try:
-        import torch_mlu  # noqa: F401
-    except ModuleNotFoundError as exc:
-        if exc.name != "torch_mlu":
-            raise
-
-
 def parse_args() -> argparse.Namespace:
     parser = argparse.ArgumentParser(
         description="Benchmark Crius parallel tuner for a Megatron GPT workload."
@@ -91,13 +83,12 @@ def main() -> int:
     import torch
     from torch import nn
 
-    enable_mlu_backend()
 
     from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
     from megatron.core.transformer.transformer_config import TransformerConfig
 
     from crius.core.tuner import CriusParallelTuner
-    from crius.global_envs import global_configs, logger
+    from crius.global_envs import global_configs
     from crius.loader import ModelLoader, ShadowModelLoader
     from crius.model_parallel.utils import ParallelismPlan
     from crius.train_backend.megatron.gpt_model import GPTModel
@@ -131,14 +122,8 @@ def main() -> int:
     global_configs.sequence_length = seq_len
     global_configs.hidden_size = args.hidden_size
 
-    if device == "cpu":
-        logger.warning(
-            "Shape propagation currently hangs in CPU mode, or is probably extremely slow. "
-            "Using shadow model loader with an MLU fake device."
-        )
-        device = "mlu"
-        global_configs.current_device = torch.device(device)
-        global_configs.use_shadow_model_loader = True
+    global_configs.current_device = torch.device(device)
+    global_configs.use_shadow_model_loader = True
 
     proto_parallelism_plan = ParallelismPlan(
         pipeline_type="1f1b",
@@ -154,7 +139,7 @@ def main() -> int:
     global_configs.comm_op_insert_rules = {
         "all_reduce:tp:forward": {
             "after_markers": ["self_attention_linear_proj_weight", "mlp_linear_fc2_weight"],
-            "after_nodes": ["contiguous"],
+            "after_nodes": ["matmul"],
             "interval": 1,
             "pass": "forward",
             "parallelism": "tp",
@@ -169,8 +154,8 @@ def main() -> int:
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
```

## Megatron-LM 源码补丁

```diff
diff --git a/megatron/core/distributed/param_and_grad_buffer.py b/megatron/core/distributed/param_and_grad_buffer.py
index 351ff9e..b43e36c 100644
--- a/megatron/core/distributed/param_and_grad_buffer.py
+++ b/megatron/core/distributed/param_and_grad_buffer.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
 
 import logging
@@ -141,7 +142,7 @@ class _ParamAndGradBucketGroup:
         assert not norm_is_nan, (
             f'Rank {global_rank}: found NaN in local grad norm in '
             f'backward pass before data-parallel communication collective. '
-            f'Device: {torch.cuda.current_device()}, node: {os.uname()[1]}'
+            f'Device: {accelerator.current_device()}, node: {os.uname()[1]}'
         )
 
     def start_param_sync(self, force_sync: bool = False):
@@ -242,6 +243,13 @@ class _ParamAndGradBucketGroup:
             if bucket.gradient_scaling_factor != 1.0:
                 bucket.grad_data *= bucket.gradient_scaling_factor
 
+        if (
+            torch.distributed.get_world_size(self.data_parallel_group) == 1
+            and not self.ddp_config.overlap_grad_reduce
+            and not self.ddp_config.use_distributed_optimizer
+        ):
+            return
+
         # Decide reduce_op.
         reduce_op = torch.distributed.ReduceOp.SUM
         if self.ddp_config.average_in_collective:
@@ -499,13 +507,13 @@ class _ParamAndGradBuffer:
             self.param_data = torch.zeros(
                 self.numel,
                 dtype=self.param_dtype,
-                device=torch.cuda.current_device(),
+                device=DEVICE,
                 requires_grad=False,
             )
         self.grad_data = torch.zeros(
             self.numel,
             dtype=self.grad_dtype,
-            device=torch.cuda.current_device(),
+            device=DEVICE,
             requires_grad=False,
         )
 
diff --git a/megatron/core/optimizer/clip_grads.py b/megatron/core/optimizer/clip_grads.py
index 708ccd0..7bff15a 100644
--- a/megatron/core/optimizer/clip_grads.py
+++ b/megatron/core/optimizer/clip_grads.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
 
 """Gradient clipping."""
@@ -80,7 +81,7 @@ def get_grad_norm_fp32(
     # Calculate norm.
     if norm_type == inf:
         total_norm = max(grad.abs().max() for grad in grads_for_norm)
-        total_norm_cuda = torch.tensor([float(total_norm)], dtype=torch.float, device='cuda')
+        total_norm_cuda = torch.tensor([float(total_norm)], dtype=torch.float, device=DEVICE)
         # Take max across all model-parallel GPUs.
         torch.distributed.all_reduce(
             total_norm_cuda, op=torch.distributed.ReduceOp.MAX, group=model_parallel_group
@@ -89,7 +90,7 @@ def get_grad_norm_fp32(
 
     else:
         if norm_type == 2.0:
-            dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
+            dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device=DEVICE)
             # Use apex's multi-tensor applier for efficiency reasons.
             # Multi-tensor applier takes a function and a list of list
             # and performs the operation on that list all in one kernel.
@@ -101,7 +102,7 @@ def get_grad_norm_fp32(
                     False,  # no per-parameter norm
                 )
             else:
-                grad_norm = torch.tensor([0], dtype=torch.float, device='cuda')
+                grad_norm = torch.tensor([0], dtype=torch.float, device=DEVICE)
             # Since we will be summing across data parallel groups,
             # we need the pow(norm-type).
             total_norm = grad_norm**norm_type
@@ -139,13 +140,13 @@ def clip_grad_by_total_norm_fp32(
     grads = []
     for param in parameters:
         if param.grad is not None:
-            assert param.grad.type() == 'torch.cuda.FloatTensor'
+            assert param.grad.device == DEVICE and param.grad.dtype == torch.float32
             grads.append(param.grad.detach())
 
     # Scale.
     clip_coeff = max_norm / (total_norm + 1.0e-6)
     if clip_coeff < 1.0:
-        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
+        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device=DEVICE)
         multi_tensor_applier(
             multi_tensor_scale_impl, dummy_overflow_buf, [grads, grads], clip_coeff
         )
@@ -173,7 +174,7 @@ def count_zeros_fp32(
     #   - grad should not be none
     #   - parameter should not be shared
     #   - should not be a replica due to tensor model parallelism
-    total_num_zeros = torch.tensor([0.0], dtype=torch.float, device='cuda')
+    total_num_zeros = torch.tensor([0.0], dtype=torch.float, device=DEVICE)
     for param in parameters:
         grad_not_none = param.grad is not None
         is_not_shared = param_is_not_shared(param)
diff --git a/megatron/core/optimizer/grad_scaler.py b/megatron/core/optimizer/grad_scaler.py
index abdd1e7..8ba8f7a 100644
--- a/megatron/core/optimizer/grad_scaler.py
+++ b/megatron/core/optimizer/grad_scaler.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
 
 """Megatron grad scaler."""
@@ -12,7 +13,7 @@ class MegatronGradScaler(ABC):
     def __init__(self, initial_scale: float):
         """Initialize scale value with the input initial scale."""
         assert initial_scale > 0.0
-        self._scale = torch.tensor([initial_scale], dtype=torch.float, device='cuda')
+        self._scale = torch.tensor([initial_scale], dtype=torch.float, device=DEVICE)
 
     @property
     def scale(self):
@@ -85,13 +86,13 @@ class DynamicGradScaler(MegatronGradScaler):
         # Lower bound on the scale.
         assert min_scale > 0.0
         assert min_scale <= initial_scale
-        self.min_scale = torch.tensor([min_scale], dtype=torch.float, device='cuda')
+        self.min_scale = torch.tensor([min_scale], dtype=torch.float, device=DEVICE)
         # Growth and backoff factors for the scale.
         assert growth_factor > 1.0
-        self.growth_factor = torch.tensor([growth_factor], dtype=torch.float, device='cuda')
+        self.growth_factor = torch.tensor([growth_factor], dtype=torch.float, device=DEVICE)
         assert backoff_factor < 1.0
         assert backoff_factor > 0.0
-        self.backoff_factor = torch.tensor([backoff_factor], dtype=torch.float, device='cuda')
+        self.backoff_factor = torch.tensor([backoff_factor], dtype=torch.float, device=DEVICE)
         # Interval over which if we don't see any inf/nan,
         # we will scale the grad scale by the growth factor.
         assert growth_interval > 0
@@ -137,6 +138,6 @@ class DynamicGradScaler(MegatronGradScaler):
         return state_dict
 
     def load_state_dict(self, state_dict: Dict):
-        self._scale = state_dict['scale'].cuda(torch.cuda.current_device())
+        self._scale = state_dict['scale'].to(DEVICE)
         self._growth_tracker = state_dict['growth_tracker']
         self._hysteresis_tracker = state_dict['hysteresis_tracker']
diff --git a/megatron/core/optimizer/optimizer.py b/megatron/core/optimizer/optimizer.py
index 4d2b1af..774503d 100644
--- a/megatron/core/optimizer/optimizer.py
+++ b/megatron/core/optimizer/optimizer.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
 
 """Megatron optimizer."""
@@ -317,7 +318,7 @@ class MixedPrecisionOptimizer(MegatronOptimizer):
         # Note that we keep this for the cases that grad scaler is none.
         # We still record nan/inf if we have a bfloat16 with a grad scaler.
         if self.grad_scaler:
-            self.found_inf = torch.tensor([0.0], dtype=torch.float, device='cuda')
+            self.found_inf = torch.tensor([0.0], dtype=torch.float, device=DEVICE)
 
         # Dummy tensor needed for apex multi-apply tensor.
         # For bfloat, we don't have multi-tensor apply and for now
@@ -325,11 +326,11 @@ class MixedPrecisionOptimizer(MegatronOptimizer):
         if self.config.bf16:
             self._dummy_overflow_buf = None
         else:
-            self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
+            self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device=DEVICE)
 
         # In case grad scaler is not passed, define the unity scale.
         if self.grad_scaler is None:
-            self._scale_one = torch.tensor([1.0], dtype=torch.float, device='cuda')
+            self._scale_one = torch.tensor([1.0], dtype=torch.float, device=DEVICE)
 
     def get_loss_scale(self):
         if self.grad_scaler is None:
@@ -499,7 +500,7 @@ class Float16OptimizerWithFloat16Params(MixedPrecisionOptimizer):
                 if param.requires_grad:
 
                     # float16 params:
-                    if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
+                    if param.device == DEVICE and param.dtype in (torch.float16, torch.bfloat16):
                         float16_params_this_group.append(param)
                         # Create a copy
                         main_param = param.detach().clone().float()
@@ -515,16 +516,16 @@ class Float16OptimizerWithFloat16Params(MixedPrecisionOptimizer):
                         if param in self.optimizer.state:
                             self.optimizer.state[main_param] = self.optimizer.state.pop(param)
                     # fp32 params.
-                    elif param.type() == 'torch.cuda.FloatTensor':
+                    elif param.device == DEVICE and param.dtype == torch.float32:
                         fp32_params_this_group.append(param)
                         param_group['params'][i] = param
 
                     else:
                         raise TypeError(
                             'Wrapped parameters must be one of '
-                            'torch.cuda.FloatTensor,  '
-                            'torch.cuda.HalfTensor, or '
-                            'torch.cuda.BFloat16Tensor. '
+                            'accelerator.FloatTensor,  '
+                            'accelerator.HalfTensor, or '
+                            'accelerator.BFloat16Tensor. '
                             'Received {}'.format(param.type())
                         )
 
@@ -715,7 +716,7 @@ class FP32Optimizer(MegatronOptimizer):
 
         super(FP32Optimizer, self).__init__(optimizer, config, init_state_fn)
 
-        self._scale = torch.tensor([1.0], dtype=torch.float, device='cuda')
+        self._scale = torch.tensor([1.0], dtype=torch.float, device=DEVICE)
 
     def zero_grad(self, set_to_none=True):
         """Copied from torch.optim.optimizer"""
diff --git a/megatron/core/pipeline_parallel/schedules.py b/megatron/core/pipeline_parallel/schedules.py
index f082dbc..51b2d75 100644
--- a/megatron/core/pipeline_parallel/schedules.py
+++ b/megatron/core/pipeline_parallel/schedules.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 
 import contextlib
@@ -444,7 +445,7 @@ def forward_backward_no_pipelining(
 
     forward_data_store = []
     input_tensor, output_tensor_grad = None, None
-    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")
+    total_num_tokens = torch.zeros([], dtype=torch.int, device=DEVICE)
     with no_sync_func():
         for i in range(num_microbatches - 1):
             output_tensor, num_tokens = forward_step(
@@ -619,7 +620,7 @@ def forward_backward_pipelining_with_interleaving(
 
     input_tensors = [[] for _ in range(len(model))]
     output_tensors = [[] for _ in range(len(model))]
-    total_num_tokens = torch.tensor(0, dtype=torch.int).cuda()
+    total_num_tokens = torch.tensor(0, dtype=torch.int).to(DEVICE)
 
     forward_data_store = []
     if not forward_only:
@@ -1380,7 +1381,7 @@ def forward_backward_pipelining_without_interleaving(
     # Input, output tensors only need to be saved when doing backward passes
     input_tensors = None
     output_tensors = None
-    total_num_tokens = torch.tensor(0, dtype=torch.int).cuda()
+    total_num_tokens = torch.tensor(0, dtype=torch.int).to(DEVICE)
 
     if not forward_only:
         input_tensors = []
diff --git a/megatron/core/tensor_parallel/random.py b/megatron/core/tensor_parallel/random.py
index 3724f81..9dac0f4 100644
--- a/megatron/core/tensor_parallel/random.py
+++ b/megatron/core/tensor_parallel/random.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 
 # Parts of the code here are adapted from PyTorch
@@ -8,8 +9,6 @@ import logging
 
 import torch
 from torch import _C
-from torch.cuda import _lazy_call
-from torch.cuda import device as device_ctx_manager
 from torch.utils.checkpoint import detach_variable
 
 from megatron.core.parallel_state import (
@@ -27,37 +26,7 @@ _DATA_PARALLEL_RNG_TRACKER_NAME = 'data-parallel-rng'
 
 
 def _set_cuda_rng_state(new_state, device=-1):
-    """Sets the random number generator state of the current GPU.
-
-    Argumentss:
-        new_state (torch.ByteTensor): The desired state
-    This function is adapted from PyTorch repo (torch.cuda.set_rng_state)
-    with a single change: the input state is not cloned. Cloning caused
-    major performance issues for +4 GPU cases.
-    """
-    if hasattr(_C, '_cuda_setRNGState') and callable(_C._cuda_setRNGState):
-        # older PyTorch
-        def cb():
-            with device_ctx_manager(device):
-                _C._cuda_setRNGState(new_state)
-
-    else:
-        # newer PyTorch
-        if device == -1:
-            device = torch.device('cuda')
-        elif isinstance(device, str):
-            device = torch.device(device)
-        elif isinstance(device, int):
-            device = torch.device('cuda', device)
-
-        def cb():
-            idx = device.index
-            if idx is None:
-                idx = torch.cuda.current_device()
-            default_generator = torch.cuda.default_generators[idx]
-            default_generator.set_state(new_state)
-
-    _lazy_call(cb)
+    accelerator.set_rng_state(new_state, DEVICE if device == -1 else device)
 
 
 def get_expert_parallel_rng_tracker_name():
@@ -125,10 +94,10 @@ class CudaRNGStatesTracker:
         if name in self.states_:
             raise Exception('cuda rng state {} already exists'.format(name))
         # Get the current rng state.
-        orig_rng_state = torch.cuda.get_rng_state()
+        orig_rng_state = accelerator.get_rng_state()
         # Set the new state and store it.
-        torch.cuda.manual_seed(seed)
-        self.states_[name] = torch.cuda.get_rng_state()
+        accelerator.manual_seed(seed)
+        self.states_[name] = accelerator.get_rng_state()
         # Reset rng state to what it was.
         _set_cuda_rng_state(orig_rng_state)
 
@@ -140,7 +109,7 @@ class CudaRNGStatesTracker:
         if name not in self.states_:
             raise Exception('cuda rng state {} is not added'.format(name))
         # Store current rng state.
-        orig_cuda_rng_state = torch.cuda.get_rng_state()
+        orig_cuda_rng_state = accelerator.get_rng_state()
         # Set rng state to the desired one
         _set_cuda_rng_state(self.states_[name])
         # Record cpu RNG state
@@ -153,7 +122,7 @@ class CudaRNGStatesTracker:
             if not torch.all(cpu_rng_state == torch.get_rng_state()).item():
                 logging.getLogger(__name__).warning('CPU RNG state changed within GPU RNG context')
             # Update the current rng state for later use.
-            self.states_[name] = torch.cuda.get_rng_state()
+            self.states_[name] = accelerator.get_rng_state()
             # And set the state to the original state we started with.
             _set_cuda_rng_state(orig_cuda_rng_state)
 
@@ -193,7 +162,7 @@ def model_parallel_cuda_manual_seed(seed):
     """Initialize model parallel cuda seed.
 
     This function should be called after the model parallel is
-    initialized. Also, no torch.cuda.manual_seed should be called
+    initialized. Also, no accelerator.manual_seed should be called
     after this function. Basically, this is replacement for that
     function.
     Two set of RNG states are tracked:
@@ -213,7 +182,7 @@ def model_parallel_cuda_manual_seed(seed):
     initialize_rng_tracker()
     _CUDA_RNG_STATE_TRACKER.reset()
     # Set the default state.
-    torch.cuda.manual_seed(data_parallel_seed)
+    accelerator.manual_seed(data_parallel_seed)
     _CUDA_RNG_STATE_TRACKER.add(_DATA_PARALLEL_RNG_TRACKER_NAME, data_parallel_seed)
 
     # and model parallel state.
@@ -229,7 +198,7 @@ class CheckpointFunction(torch.autograd.Function):
     """Checkpoint Function
 
     This function is adapted from torch.utils.checkpoint with two main changes:
-    1) torch.cuda.set_rng_state is replaced with `_set_cuda_rng_state`
+    1) accelerator.set_rng_state is replaced with `_set_cuda_rng_state`
     2) the states in the model parallel tracker are also properly tracked/set/reset.
     """
 
@@ -240,7 +209,7 @@ class CheckpointFunction(torch.autograd.Function):
 
         # Copy the rng states.
         ctx.fwd_cpu_rng_state = torch.get_rng_state()
-        ctx.fwd_cuda_rng_state = torch.cuda.get_rng_state()
+        ctx.fwd_cuda_rng_state = accelerator.get_rng_state()
         ctx.fwd_cuda_rng_state_tracker = get_cuda_rng_tracker().get_states()
 
         with torch.no_grad():
@@ -274,7 +243,7 @@ class CheckpointFunction(torch.autograd.Function):
 
         # Store the current states.
         bwd_cpu_rng_state = torch.get_rng_state()
-        bwd_cuda_rng_state = torch.cuda.get_rng_state()
+        bwd_cuda_rng_state = accelerator.get_rng_state()
         bwd_cuda_rng_state_tracker = get_cuda_rng_tracker().get_states()
 
         # Set the states to what it used to be before the forward pass.
diff --git a/megatron/core/transformer/module.py b/megatron/core/transformer/module.py
index c89acec..354422c 100644
--- a/megatron/core/transformer/module.py
+++ b/megatron/core/transformer/module.py
@@ -115,7 +115,7 @@ def fp32_to_float16(val, float16_convertor):
         val_typecheck = val
         if isinstance(val_typecheck, (Parameter, Variable)):
             val_typecheck = val.data
-        if isinstance(val_typecheck, _FLOAT_TYPES):
+        if isinstance(val_typecheck, torch.Tensor) and val_typecheck.dtype == torch.float32:
             val = float16_convertor(val)
         return val
 
@@ -127,7 +127,7 @@ def float16_to_fp32(val):
         val_typecheck = val
         if isinstance(val_typecheck, (Parameter, Variable)):
             val_typecheck = val.data
-        if isinstance(val_typecheck, (_BF16_TYPES, _HALF_TYPES)):
+        if isinstance(val_typecheck, torch.Tensor) and val_typecheck.dtype in (torch.bfloat16, torch.float16):
             val = val.float()
         return val
 
diff --git a/megatron/core/utils.py b/megatron/core/utils.py
index b0de950..0cbecfa 100644
--- a/megatron/core/utils.py
+++ b/megatron/core/utils.py
@@ -1,3 +1,4 @@
+from arena_s3000_device import DEVICE, accelerator
 # Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 
 """Utility functions used throughout Megatron core"""
@@ -102,7 +103,7 @@ class GlobalMemoryBuffer:
             or self.buffer[(name, dtype)].numel() < required_len
         ):
             self.buffer[(name, dtype)] = torch.empty(
-                required_len, dtype=dtype, device=torch.cuda.current_device(), requires_grad=False
+                required_len, dtype=dtype, device=DEVICE, requires_grad=False
             )
 
         return self.buffer[(name, dtype)][0:required_len].view(*tensor_shape)
@@ -487,7 +488,7 @@ def local_multi_tensor_l2_norm(chunk_size, noop_flag, tensor_lists, per_tensor,
     """
     l2 = [[(torch.norm(tensor)) for tensor in tensor_list] for tensor_list in tensor_lists]
     l2_reduced = torch.norm(torch.tensor(l2))
-    l2_cuda = torch.tensor([float(l2_reduced)], dtype=torch.float, device='cuda')
+    l2_cuda = torch.tensor([float(l2_reduced)], dtype=torch.float, device=DEVICE)
     return l2_cuda, None
 
 
@@ -633,10 +634,10 @@ class StragglerDetector:
         bdata (bool): when true, just collect get_batch
         dev (int): cuda device
         evt_q (LifoQueue): cuda event queue
-        start_gemm_ev (list[torch.cuda.Event]): cuda start event
-        stop_gemm_ev (list[torch.cuda.Event]): cuda stop event
-        start_data_ev (list[torch.cuda.Event]): cuda start event
-        stop_data_ev (list[torch.cuda.Event]): cuda stop event
+        start_gemm_ev (list[accelerator.Event]): cuda start event
+        stop_gemm_ev (list[accelerator.Event]): cuda stop event
+        start_data_ev (list[accelerator.Event]): cuda start event
+        stop_data_ev (list[accelerator.Event]): cuda stop event
         start_gemm_tm (list[int]): start time (wallclock)
         stop_gemm_tm (list[int]): stop time (wallclock)
         start_data_tm (list[int]): start time for get_batch
@@ -683,10 +684,10 @@ class StragglerDetector:
         self.bdata: bool = False
         self.dev: Union[torch.device, int, None] = None
         self.evt_q: Union[queue.LifoQueue, None] = None
-        self.start_gemm_ev: List[torch.cuda.Event] = []
-        self.stop_gemm_ev: List[torch.cuda.Event] = []
-        self.start_data_ev: List[torch.cuda.Event] = []
-        self.stop_data_ev: List[torch.cuda.Event] = []
+        self.start_gemm_ev: List[accelerator.Event] = []
+        self.stop_gemm_ev: List[accelerator.Event] = []
+        self.start_data_ev: List[accelerator.Event] = []
+        self.stop_data_ev: List[accelerator.Event] = []
         self.start_gemm_tm: List[int] = []
         self.stop_gemm_tm: List[int] = []
         self.start_data_tm: List[int] = []
@@ -736,7 +737,7 @@ class StragglerDetector:
         self.stop = self.null_method
         self._off = True
         # No CUDA, No Support
-        if torch.cuda.is_available():
+        if accelerator.is_available():
             self._off = not enabled
             self.world = world
             self.rank = rank
@@ -756,12 +757,12 @@ class StragglerDetector:
             self.stop_data_tm = []
             backend = torch.distributed.get_backend()
             if backend == "nccl":
-                self.dev = torch.cuda.current_device()
+                self.dev = accelerator.current_device()
             else:
                 self.dev = torch.device("cpu")
             # cache some events
             for _ in range(prefill):
-                self.evt_q.put(torch.cuda.Event(enable_timing=True))
+                self.evt_q.put(accelerator.Event(enable_timing=True))
             if self.rank == 0:
                 # Start the controller
                 self._controller()
@@ -806,8 +807,8 @@ class StragglerDetector:
             sev = self.evt_q.get()  # no try-catch
             eev = self.evt_q.get()  # no try-catch
         else:
-            sev = torch.cuda.Event(enable_timing=True)
-            eev = torch.cuda.Event(enable_timing=True)
+            sev = accelerator.Event(enable_timing=True)
+            eev = accelerator.Event(enable_timing=True)
         # First check if this start is for data
         if self.bdata:
             self.start_data_ev.append(sev)
@@ -878,11 +879,11 @@ class StragglerDetector:
         elif ls_bs != ls_be:
             logger.warning(f"get_batch Start/Stop out of sync {ls_bs}/{ls_be}")
         else:
-            temp = torch.cuda.temperature()
-            power = torch.cuda.power_draw()
-            util = torch.cuda.utilization()
-            clock = torch.cuda.clock_rate()
-            torch.cuda.synchronize()
+            temp = accelerator.temperature()
+            power = accelerator.power_draw()
+            util = accelerator.utilization()
+            clock = accelerator.clock_rate()
+            accelerator.synchronize()
             # Process Events
             for i in range(ls_ev):
                 e_ev = self.start_gemm_ev[i].elapsed_time(self.stop_gemm_ev[i])
```
