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

from scripts import bench_parallel_tuner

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

    entry = Path(bench_parallel_tuner.__file__).resolve()

    native_planner = CriusParallelPlanner.generate_pareto_optimal_plans
    tune = CriusParallelTuner.tune
    estimate = CriusDistProfiler.profile
    estimate_pipeline = CriusDistProfiler._model_e2e_pipeline_latency_with_oom_check
    scored = {}
    original_estimates = {}
    required = {
        ((2, 1, 1), (layer_count,)),
        ((1, 2, 1), (3, 1)),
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
            return bench_parallel_tuner.main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
