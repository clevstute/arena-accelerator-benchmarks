#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
container=arena-s3000-torch
log="arena-s3000-test5-4layer-vocab-cost-$(date +%Y%m%d-%H%M%S).log"
printf 'TEST5_S3000_4L_LOG %s/%s\n' "$PWD" "$log"
docker start "$container" >/dev/null

docker exec -i "$container" bash -s <<'CONTAINER' 2>&1 | tee "$log"
set -eo pipefail
root=/opt/arena-s3000-build/source-2.5.0
workloads=/opt/arena-s3000-build/workloads
bundle="$workloads/arena-s3000-tp2-smoke-v1"
source "$root/venv/bin/activate"
export MUSA_HOME="$root/sdk"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/musa:$MUSA_HOME/lib"
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$bundle:$bundle/crius-torch:$bundle/Megatron-LM"

original_profile="$workloads/arena-s3000-test5-profile.ZJmhbb/s3000-dual-profile.pkl"
if [[ ! -s "$original_profile" ]]; then
    printf 'The original sequence-256 profile is missing: %s\n' "$original_profile" >&2
    exit 1
fi

output=$(mktemp -d "$workloads/arena-s3000-test5-4layer-vocab-cost.XXXXXX")
export ARENA_TEST5_SEQ=256 ARENA_S3000_PROFILE="$output/s3000-dual-profile.pkl"
cp -- "$original_profile" "$ARENA_S3000_PROFILE"
printf 'TEST5_S3000_4L_DIR %s\n' "$output"
printf 'TEST5_S3000_4L_PROFILE_SOURCE %s\n' "$original_profile"

cat > "$output/measure_vocab_communication.py" <<'PY'
import json
import math
import sys
from datetime import timedelta
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from arena_s3000_device import DEVICE, RANK, accelerator
from run_arena_s3000 import configure_host_staged_collectives


@record
def main():
    output = Path(sys.argv[1])
    seq_length, micro_batch_size = map(int, sys.argv[2:])
    shape = (seq_length, micro_batch_size)
    operations = (dist.ReduceOp.MAX, dist.ReduceOp.SUM, dist.ReduceOp.SUM)
    expected_values = (2, 3, 3)
    warmup, samples = 10, 50
    accelerator.set_device(DEVICE)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    try:
        tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
        staged = configure_host_staged_collectives()
        buffers = [torch.empty(shape, dtype=torch.float32, device=DEVICE) for _ in operations]
        times_ms = []
        for index in range(warmup + samples):
            for tensor in buffers:
                tensor.fill_(RANK + 1)
            accelerator.synchronize()
            dist.barrier(group=tp_group)
            start = perf_counter()
            for tensor, operation in zip(buffers, operations):
                dist.all_reduce(tensor, op=operation, group=tp_group)
            accelerator.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000
            if index >= warmup:
                times_ms.append(elapsed_ms)

        if staged["all_reduce"] != len(operations) * (warmup + samples):
            raise RuntimeError(f"Unexpected device all-reduce count: {staged}")
        if not all(torch.all(tensor == value).item() for tensor, value in zip(buffers, expected_values)):
            raise RuntimeError(f"Vocabulary all-reduce check failed on rank {RANK}")
        slower_rank = torch.tensor(times_ms, dtype=torch.float64, device="cpu")
        dist.all_reduce(slower_rank, op=dist.ReduceOp.MAX)
        times_ms = slower_rank.tolist()
        if not all(0 < value < math.inf for value in times_ms):
            raise RuntimeError("Invalid vocabulary communication timings")
        if RANK == 0:
            report = {
                "tp_degree": 2,
                "sequence_length": seq_length,
                "micro_batch_size": micro_batch_size,
                "tensor_shape": list(shape),
                "dtype": "float32",
                "reductions": ["max", "sum", "sum"],
                "transport": "gloo_cpu_staged",
                "warmup_samples": warmup,
                "timed_samples": samples,
                "per_microbatch_ms": mean(times_ms),
            }
            output.write_text(json.dumps(report, indent=2) + "\n")
            print("TEST5_S3000_4L_VOCAB_COMM", json.dumps(report), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
PY

cat > "$output/tune.py" <<'PY'
import json
import logging
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.elastic.multiprocessing.errors import record
from torch.fx.passes import shape_prop

# The training adapter expects two local ranks. Only the adapter import sees
# those values. The tuner itself starts a one-rank virtual process group.
with patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}):
    import arena_s3000_device

accelerator = arena_s3000_device.accelerator
arena_s3000_device.DEVICE = torch.device("cpu")

from crius.compile import postcompile
from crius.core.grid_planner.planner import CriusParallelPlanner
from crius.core.profiler import CriusDistProfiler
from crius.core.tuner import CriusParallelTuner
from crius.global_envs import global_configs, logger
from crius.train_backend.megatron.gpt_model import GPTModel
from megatron.core.tensor_parallel import get_cuda_rng_tracker


class GraphShapeProp(shape_prop.ShapeProp):
    def __init__(self, module):
        super().__init__(module, fake_mode=FakeTensorMode(allow_non_fake_inputs=True))


def virtual_vocab_loss(self, labels, logits):
    # The virtual graph has one rank and its logits already cover the vocabulary.
    return F.cross_entropy(logits.float().permute(1, 2, 0), labels, reduction="none")


def layout_key(plan):
    return (
        (plan.tensor_parallel_degree, plan.pipeline_parallel_degree, plan.data_parallel_degree),
        tuple(int(count) for count in plan.pipeline_num_layers_per_stage),
    )


def describe(plan, latency):
    degrees, layers = layout_key(plan)
    return {
        "tp_pp_dp": list(degrees),
        "stage_layers": list(layers),
        "partition_method": plan.pipeline_stage_partition_method,
        "estimated_forward_backward_ms": latency,
    }


def include_even_partitions(planner, grid, precompiled_graph, generate_native):
    # Keep the native split in each PP grid and add the even split when it differs.
    # The installed training adapter replays TP and PP with DP=1.
    native = generate_native(planner, grid, precompiled_graph)
    candidates = [plan for plan in native if plan.data_parallel_degree == 1]
    entry = next(
        plan for plan in planner._enumerate_candidate_parallelism_plans(grid)
        if plan.data_parallel_degree == 1
    )
    pp = entry.pipeline_parallel_degree
    if entry.num_layers % pp:
        raise RuntimeError("This test requires equal-sized transformer-layer groups.")
    equal_layers = (entry.num_layers // pp,) * pp
    key = ((entry.tensor_parallel_degree, pp, 1), equal_layers)
    if any(layout_key(plan) == key for plan in candidates):
        return candidates

    entry.pipeline_stage_partition_method = "uniform"
    graph, backward = postcompile(precompiled_graph, entry)
    planner.partition_pipeline_stages(graph, entry, backward, grid)
    markers = entry.pipeline_boundary_start_marker
    observed = [
        node.stage_index for node in graph.nodes
        if node.op == "call_module" and "L__self___module" in str(node.target)
        and any(marker in str(node.target) for marker in markers)
    ]
    expected = [stage for stage, count in enumerate(equal_layers) for _ in range(count)]
    if layout_key(entry) != key or observed != expected:
        raise RuntimeError(f"Unexpected transformer-layer boundaries: {observed}; expected {expected}.")
    entry.graph, entry.bw_graph = graph, backward
    return [*candidates, entry]


@record
def main():
    accelerator.set_device(0)
    global_configs.per_device_memory_capacity_in_gb = min(
        accelerator.get_device_properties(i).total_memory for i in range(2)
    ) / 1024**3
    logger.setLevel(logging.INFO)
    profile = Path(os.environ["ARENA_S3000_PROFILE"])
    layer_count = int(sys.argv[sys.argv.index("--num-layers") + 1])
    plan_path = profile.with_name("s3000-test5-plan.json")
    vocab_profile = json.loads(profile.with_name("vocab-communication.json").read_text())
    sequence_length = int(sys.argv[sys.argv.index("--seq-len") + 1])
    batch_size = int(sys.argv[sys.argv.index("--batch-size") + 1])
    num_microbatches = int(sys.argv[sys.argv.index("--num-micro-batches") + 1])
    micro_batch_size = batch_size // num_microbatches
    vocab_ms = float(vocab_profile["per_microbatch_ms"])
    if (
        batch_size % num_microbatches
        or vocab_profile["tensor_shape"] != [sequence_length, micro_batch_size]
        or vocab_profile["tp_degree"] != 2
        or vocab_profile["dtype"] != "float32"
        or vocab_profile["reductions"] != ["max", "sum", "sum"]
        or vocab_profile["transport"] != "gloo_cpu_staged"
        or not 0 < vocab_ms < math.inf
    ):
        raise RuntimeError(f"Vocabulary communication profile does not match this test: {vocab_profile}")

    entry = Path("scripts/bench_parallel_tuner.py").resolve()
    source = entry.read_text(encoding="utf-8")
    start = source.index('    if device == "cpu":\n')
    end = source.index("    proto_parallelism_plan =", start)
    source = (
        source[:start]
        + "    global_configs.current_device = torch.device(device)\n"
        + "    global_configs.use_shadow_model_loader = True\n\n"
        + source[end:]
    )
    scope = {"__name__": "arena_s3000_tuner", "__file__": str(entry)}
    exec(compile(source, str(entry), "exec"), scope)
    scope["enable_mlu_backend"] = lambda: None

    native_planner = CriusParallelPlanner.generate_pareto_optimal_plans
    tune = CriusParallelTuner.tune
    estimate = CriusDistProfiler.profile
    estimate_pipeline = CriusDistProfiler._model_e2e_pipeline_latency_with_oom_check
    scored = {}
    original_estimates = {}
    required = {
        ((2, 1, 1), (layer_count,)),
        ((1, 2, 1), (layer_count // 2, layer_count // 2)),
    }

    def expand_grid(self, grid, precompiled_graph):
        # Call the original method before appending the explicit configuration.
        return include_even_partitions(self, grid, precompiled_graph, native_planner)

    def model_with_vocab_cost(self, stages, grad_sync, p2p, parallelism_plan, only_forward=False):
        key = layout_key(parallelism_plan)
        unadjusted = estimate_pipeline(self, stages, grad_sync, p2p, parallelism_plan, only_forward)
        original_estimates[key] = float(unadjusted)
        if parallelism_plan.tensor_parallel_degree == 1:
            return unadjusted
        if parallelism_plan.tensor_parallel_degree != vocab_profile["tp_degree"]:
            raise RuntimeError(f"Vocabulary communication sampling does not cover {key}")
        # Restore the staged FP32 MAX/SUM/SUM hidden by the single-rank tracing loss.
        # The original Crius formula accounts for the number of microbatches.
        adjusted = [list(stage) for stage in stages]
        adjusted[-1][0] += vocab_ms
        return estimate_pipeline(self, adjusted, grad_sync, p2p, parallelism_plan, only_forward)

    def show_candidate(self, *args, **kwargs):
        kwargs["check_oom"] = True
        estimate_ms = estimate(self, *args, **kwargs)
        latency = float(estimate_ms) if estimate_ms is not None else math.inf
        candidate = kwargs["parallelism_plan"]
        valid = 0 < latency < math.inf
        proposal = describe(candidate, latency if valid else None)
        key = layout_key(candidate)
        unadjusted = original_estimates.get(key)
        proposal["estimated_before_vocab_ms"] = unadjusted
        proposal["vocab_added_to_estimate_ms"] = latency - unadjusted if valid else None
        scored[key] = proposal
        print("TEST5_S3000_4L_VOCAB_CANDIDATE", json.dumps(proposal), flush=True)
        return latency if valid else math.inf

    def save_selection(self, *args, **kwargs):
        selected, latency = tune(self, *args, **kwargs)
        if not required.issubset(scored):
            raise RuntimeError(f"The required layouts did not all reach the scorer: {scored}")
        candidate_path = plan_path.with_name("candidates.json")
        candidate_path.write_text(json.dumps(list(scored.values()), indent=2) + "\n")
        if any(scored[key]["estimated_forward_backward_ms"] is None for key in required):
            raise RuntimeError(f"A required candidate has no valid estimate. See {candidate_path}")
        if selected is None or not 0 < latency < math.inf:
            raise RuntimeError(f"No valid Arena plan. Estimated latency: {latency}")
        plan = dict(scored[layout_key(selected)])
        tp, pp, dp = plan["tp_pp_dp"]
        layers = plan["stage_layers"]
        if tp * pp * dp != 2 or pp != len(layers) or sum(layers) != layer_count or min(layers) <= 0:
            raise RuntimeError(f"Invalid selected layout: {plan}")
        plan["sequence_length"] = int(os.environ["ARENA_TEST5_SEQ"])
        plan["num_layers"] = layer_count
        plan["profile_path"] = str(profile)
        plan["plan_path"] = str(plan_path)
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print("TEST5_S3000_4L_VOCAB_SELECTED", json.dumps(plan), flush=True)
        return selected, latency

    sys.argv[0] = str(entry)
    try:
        with (
            patch.object(shape_prop, "ShapeProp", GraphShapeProp),
            patch.object(GPTModel, "compute_language_model_loss", virtual_vocab_loss),
            patch.object(get_cuda_rng_tracker(), "fork", nullcontext),
            patch.object(CriusParallelPlanner, "generate_pareto_optimal_plans", expand_grid),
            patch.object(CriusParallelTuner, "tune", save_selection),
            patch.object(CriusDistProfiler, "profile", show_candidate),
            patch.object(CriusDistProfiler, "_model_e2e_pipeline_latency_with_oom_check", model_with_vocab_cost),
            torch._dynamo.config.patch(inline_inbuilt_nn_modules=False),
        ):
            return scope["main"]()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
PY

cat > "$output/benchmark.py" <<'PY'
import inspect
import json
import math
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

        def train(self, *args, **kwargs):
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
            if pp == 2 and (not config.batch_p2p_comm or config.overlap_p2p_comm or config.use_ring_exchange_p2p):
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
                    "tp_pp_dp": actual,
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

    entry = Path("scripts/bench_megatron.py").resolve()
    sys.argv = [str(entry), "--tp-degree", str(tp), "--pp-degree", str(pp), "--dp-degree", str(dp), *bench_args]
    try:
        with (
            patch.object(optimizer_module, "Adam", BenchmarkAdamW),
            patch.object(utils, "get_optimizer_and_scheduler", fixed_scale_optimizer),
            patch.object(trainer, "Trainer", TimedTrainer),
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
PY

batch_size=8
sequence_length=256
microbatches=4
workload=(
    --batch-size "$batch_size" --seq-len "$sequence_length" --num-layers 4 --hidden-size 4096
    --num-attention-heads 32 --vocab-size 50000 --num-micro-batches "$microbatches"
)
cd "$bundle/crius-torch"

timeout -k 15s 600s python -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=2 "$output/measure_vocab_communication.py" \
    "$output/vocab-communication.json" "$sequence_length" "$((batch_size / microbatches))"

timeout -k 15s 900s python -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=1 "$output/tune.py" \
    --num-gpus 2 "${workload[@]}" --profiled-data-path "$ARENA_S3000_PROFILE"

python - "$output" "$original_profile" "${workload[@]}" <<'PY'
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1])
profile_source = sys.argv[2]
workload = sys.argv[3:]
selected = json.loads((out / "s3000-test5-plan.json").read_text())
scores = json.loads((out / "candidates.json").read_text())
plans = {
    "baseline": {"tp_pp_dp": [2, 1, 1], "stage_layers": [4]},
    "pp_uniform": {"tp_pp_dp": [1, 2, 1], "stage_layers": [2, 2]},
}
for score in scores:
    if (
        score["tp_pp_dp"] == [1, 2, 1]
        and score["stage_layers"] != [2, 2]
        and score["estimated_forward_backward_ms"] is not None
    ):
        plans["pp_auto"] = score

arena_label = next(
    label for label, plan in plans.items()
    if plan["tp_pp_dp"] == selected["tp_pp_dp"] and plan["stage_layers"] == selected["stage_layers"]
)

for label, plan in plans.items():
    args = {**plan, "num_layers": 4, "sequence_length": 256}
    (out / f"{label}-plan.json").write_text(json.dumps(args, indent=2) + "\n")

measurements = {label: [] for label in plans}
for round_number, labels in enumerate((list(plans), list(reversed(plans))), 1):
    for label in labels:
        print(f"TEST5_S3000_4L_START round={round_number} case={label}", flush=True)
        result_path = out / f"{round_number}-{label}.json"
        subprocess.run([
            "timeout", "-k", "15s", "900s", sys.executable, "-u", "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", "--nproc-per-node=2", str(out / "benchmark.py"),
            str(out / f"{label}-plan.json"), label, str(round_number), str(result_path),
            *workload, "--num-iters", "7",
        ], check=True)
        run = json.loads(result_path.read_text())
        degrees, layers = plans[label]["tp_pp_dp"], plans[label]["stage_layers"]
        times = run["step_times_ms"]
        if (
            (run["case"], run["round"], run["tp_pp_dp"], run["stage_layers"])
            != (label, round_number, degrees, layers)
            or (run["num_layers"], run["sequence_length"], run["tokens_per_step"]) != (4, 256, 2048)
            or len(times) != 5 or not all(0 < value < math.inf for value in times)
        ):
            raise RuntimeError(f"Invalid training result for {label}: {run}")
        measurements[label].append(run)

results = {}
for label, runs in measurements.items():
    step_ms = mean(value for run in runs for value in run["step_times_ms"])
    results[label] = {
        "tp_pp_dp": plans[label]["tp_pp_dp"],
        "stage_layers": plans[label]["stage_layers"],
        "step_ms": step_ms,
        "forward_backward_ms": mean(run["forward_backward_ms"] for run in runs),
        "tokens_per_second": 2048000 / step_ms,
        "round_tokens_per_second": [run["tokens_per_second"] for run in runs],
    }

baseline = results["baseline"]
arena = results[arena_label]
throughput_change = (arena["tokens_per_second"] / baseline["tokens_per_second"] - 1) * 100
report = {
    "num_layers": 4,
    "sequence_length": 256,
    "global_batch_size": 8,
    "transport": "gloo_cpu_staged",
    "profile_source": profile_source,
    "vocab_communication_profile": json.loads((out / "vocab-communication.json").read_text()),
    "rounds": 2,
    "warmup_steps_per_run": 2,
    "timed_steps_per_run": 5,
    "candidate_scores": scores,
    "arena_selected": selected,
    "arena_measurement": arena_label,
    "fastest_measured_layout": max(results, key=lambda label: results[label]["tokens_per_second"]),
    "measured_layouts": results,
    "arena_vs_baseline_throughput_pct": throughput_change if arena_label != "baseline" else None,
}
(out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
print("TEST5_S3000_4L_VOCAB_COMPARISON", json.dumps(report), flush=True)
PY
CONTAINER
