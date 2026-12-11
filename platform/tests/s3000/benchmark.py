import inspect
import json
import math
import os
import runpy
import sys
from pathlib import Path
from statistics import mean
from textwrap import dedent
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from arena_s3000_device import DEVICE, RANK, accelerator
from megatron.core import optimizer as optimizer_module, parallel_state
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.utils import get_attr_wrapped_model

from crius.train_backend.megatron.gpt_model import GPTModel
from crius.train_backend.megatron import transformer_block
from crius.train_backend.megatron.training import trainer, utils
from run_arena_s3000 import configure_host_staged_collectives

BASELINE = [2, 1, 1]
PIPELINE = [1, 2, 1]
WARMUP = 2
STEPS = 5


def partition_layers(layers):
    original = transformer_block.TransformerBlock._build_layers
    if len(layers) == 1:
        return original

    def stage_index():
        return parallel_state.get_pipeline_model_parallel_rank()

    def layer_count(config):
        if len(layers) != config.pipeline_model_parallel_size or sum(layers) != config.num_layers:
            raise RuntimeError(f"Invalid pipeline partition {layers}.")
        return layers[stage_index()]

    def layer_indices(count):
        offset = sum(layers[:stage_index()])
        return range(offset, offset + count)

    source = dedent(inspect.getsource(original))
    for old, new in (
        ("self.config.num_layers // global_configs.pipeline_model_parallel_size", "layer_count(self.config)"),
        ("range(num_layers)", "layer_indices(num_layers)"),
    ):
        if source.count(old) != 1:
            raise RuntimeError("Unexpected Crius TransformerBlock implementation.")
        source = source.replace(old, new, 1)
    scope = dict(vars(transformer_block), layer_count=layer_count, layer_indices=layer_indices)
    exec(compile(source, inspect.getfile(original), "exec"), scope)
    return scope["_build_layers"]


def host_staged_p2p():
    original = dist.batch_isend_irecv
    counts = {"send": 0, "recv": 0}

    def batch(ops):
        host_ops = []
        received = []
        for op in ops:
            if op.op is dist.isend:
                buffer = op.tensor.detach().to("cpu", copy=True).contiguous()
                counts["send"] += 1
            elif op.op is dist.irecv:
                buffer = torch.empty(op.tensor.shape, dtype=op.tensor.dtype, device="cpu")
                received.append((op.tensor, buffer))
                counts["recv"] += 1
            else:
                raise RuntimeError(f"Unexpected pipeline operation: {op.op}")
            host_ops.append(dist.P2POp(op.op, buffer, op.peer, op.group, op.tag))
        for request in original(host_ops):
            request.wait()
        with torch.no_grad():
            for target, buffer in received:
                target.copy_(buffer)
        return []

    return batch, counts


class BenchmarkAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, foreach=False, fused=False)


@record
def main():
    plan_path, label, round_number, dest, *bench_args = sys.argv[1:]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if label not in ("baseline", "pp_uniform", "pp_auto"):
        raise ValueError(f"Unexpected benchmark label {label}")
    degrees = plan["tp_pp_dp"]
    if degrees not in (BASELINE, PIPELINE):
        raise RuntimeError(f"Selected layout {degrees} requires a separate training adapter.")
    tp, pp, dp = degrees
    layer_count = int(bench_args[bench_args.index("--num-layers") + 1])
    if layer_count != plan["num_layers"]:
        raise RuntimeError(f"Training layer count {layer_count} differs from the search plan.")
    layers = plan["stage_layers"]
    if len(layers) != pp or min(layers) <= 0 or sum(layers) != layer_count:
        raise RuntimeError(f"Invalid selected stage layers: {layers}.")
    if GPTModel.compute_language_model_loss is not LanguageModule.compute_language_model_loss:
        raise RuntimeError("The installed workload needs the vocabulary-parallel loss fix.")
    if accelerator.device_count() != 2:
        raise RuntimeError("Two S3000 devices are required.")
    accelerator.set_device(DEVICE)
    torch.manual_seed(1234)
    staged = configure_host_staged_collectives()
    batched_p2p, p2p_counts = host_staged_p2p()

    create_optimizer = utils.get_optimizer_and_scheduler

    def fixed_scale_optimizer(*args, **kwargs):
        kwargs["loss_scale"] = 1.0
        return create_optimizer(*args, **kwargs)

    class TimedTrainer(trainer.Trainer):
        def train_step(self):
            before_samples = self.opt_param_scheduler.num_steps
            before = self.check_weight.detach().clone()
            dist.barrier()
            accelerator.synchronize()
            start = perf_counter()
            result = super().train_step()
            accelerator.synchronize()
            full = perf_counter() - start
            fb = self.timer._records["train_step"][-1].elapsed
            if self.opt_param_scheduler.num_steps - before_samples != self.megatron_config.global_batch_size:
                raise RuntimeError(f"Optimizer update skipped on rank {RANK}.")
            if torch.equal(self.check_weight.detach().cpu(), before.cpu()):
                raise RuntimeError(f"Training weight did not change on rank {RANK}.")
            losses = result[0]
            if parallel_state.is_pipeline_last_stage():
                values = [item["lm loss"].detach().item() for item in losses]
                if len(values) != self.megatron_config.num_micro_batches or not all(map(math.isfinite, values)):
                    raise RuntimeError(f"Invalid losses on rank {RANK}: {values}.")
                if tp == 2:
                    loss = torch.tensor(values, dtype=torch.float32, device="cpu")
                    gathered = [torch.empty_like(loss) for _ in range(tp)]
                    dist.all_gather(gathered, loss, group=parallel_state.get_tensor_model_parallel_group())
                    torch.testing.assert_close(gathered[0], gathered[1], atol=1e-5, rtol=1e-3)
            self.timings.append((full, fb))
            print(f"TEST5_S3000_STEP label={label} rank={RANK} stage={self.stage} step={len(self.timings)} weight_updated=1", flush=True)
            return result

        def validate_layout(self):
            self.stage = parallel_state.get_pipeline_model_parallel_rank()
            actual = [
                parallel_state.get_tensor_model_parallel_world_size(),
                parallel_state.get_pipeline_model_parallel_world_size(),
                parallel_state.get_data_parallel_world_size(),
            ]
            config = self.megatron_config
            if (
                actual != degrees
                or config.sequence_length != plan["sequence_length"]
                or config.num_layers != layer_count
                or config.global_batch_size != 8
                or config.num_micro_batches != 4
            ):
                raise RuntimeError(f"Unexpected training layout or sequence length: {actual}, {config.sequence_length}.")
            if pp == 2 and (not config.batch_p2p_comm or not config.batch_p2p_sync
                            or config.overlap_p2p_comm or config.use_ring_exchange_p2p):
                raise RuntimeError("Pipeline replay requires synchronous batched P2P.")
            if config.cross_entropy_loss_fusion:
                raise RuntimeError("The vocabulary communication profile is for unfused cross-entropy.")
            decoder = get_attr_wrapped_model(self.model[0], "decoder")
            ids = [layer.layer_number for layer in decoder.layers]
            start = sum(layers[:self.stage]) + 1
            expected = list(range(start, start + layers[self.stage]))
            if ids != expected:
                raise RuntimeError(f"Stage {self.stage} built layers {ids}, expected {expected}.")
            self.check_weight = decoder.layers[0].mlp.linear_fc1.weight
            if self.check_weight.device != DEVICE or self.check_weight.dtype != torch.float16:
                raise RuntimeError(f"Expected FP16 training weights on {DEVICE}.")
            if tp == 2 and not getattr(self.check_weight, "tensor_model_parallel", False):
                raise RuntimeError("Missing tensor-parallel weight metadata.")
            print(f"TEST5_S3000_STAGE label={label} rank={RANK} layers={ids}", flush=True)
            return config

        def train(self, *args, **kwargs):
            config = self.validate_layout()
            self.timings = []
            result = super().train(*args, **kwargs)
            if len(self.timings) != WARMUP + STEPS:
                raise RuntimeError("Incomplete training run.")
            if tp == 2 and not all(staged.values()):
                raise RuntimeError(f"Expected staged TP collectives, got {staged}.")
            if pp == 2 and not all(p2p_counts.values()):
                raise RuntimeError(f"Expected staged PP sends and receives, got {p2p_counts}.")
            times = torch.tensor(self.timings[WARMUP:], dtype=torch.float64, device="cpu")
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            full, fb = times.T.tolist()
            if not all(0 < sub <= total < math.inf for total, sub in zip(full, fb)):
                raise RuntimeError(f"Invalid measured timings {times.tolist()}.")
            if RANK == 0:
                tokens = config.global_batch_size * config.sequence_length
                outcome = {
                    "sequence_length": config.sequence_length,
                    "num_layers": config.num_layers,
                    "case": label,
                    "round": int(round_number),
                    "tp_pp_dp": degrees,
                    "stage_layers": layers,
                    "tokens_per_step": tokens,
                    "step_times_ms": [1000 * seconds for seconds in full],
                    "step_ms": 1000 * mean(full),
                    "forward_backward_ms": 1000 * mean(fb),
                    "tokens_per_second": tokens / mean(full),
                }
                Path(dest).write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
                print("TEST5_S3000_RUN", json.dumps(outcome), flush=True)
            dist.barrier()
            print(f"TEST5_S3000_LAYOUT_PASS label={label} rank={RANK} optimizer_updates={len(self.timings)} p2p={p2p_counts}", flush=True)
            return result

    selected_trainer = TimedTrainer
    if os.environ.get("ARENA_STAGE_PROBE") == "1":
        from stage_trial import probe_trainer
        selected_trainer = probe_trainer(TimedTrainer, label)

    entry = Path("scripts/bench_megatron.py").resolve()
    sys.argv = [str(entry), "--tp-degree", str(tp), "--pp-degree", str(pp), "--dp-degree", str(dp), *bench_args]
    try:
        with (
            patch.object(optimizer_module, "Adam", BenchmarkAdamW),
            patch.object(utils, "get_optimizer_and_scheduler", fixed_scale_optimizer),
            patch.object(trainer, "Trainer", selected_trainer),
            patch.object(trainer, "time", SimpleNamespace(sleep=lambda _: None)),
            patch.object(transformer_block.TransformerBlock, "_build_layers", partition_layers(layers)),
            patch.object(dist, "batch_isend_irecv", batched_p2p),
        ):
            runpy.run_path(str(entry), run_name="__main__")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
