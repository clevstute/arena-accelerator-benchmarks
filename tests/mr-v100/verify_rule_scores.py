import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import arena_mr_vocab_tune as tuner


output = Path(os.environ["ARENA_MR_VOCAB_OUTPUT"])
activation_elements = 256 * 2 * 4096
graph_keys = {"forward": "graph", "backward": "bw_graph"}
audit = json.loads((output / "previous-audit.json").read_text(encoding="utf-8"))
audit_phases = audit["phases"]
observed = {phase: audit_phases[phase]["observed_calls_per_step_per_rank"] for phase in graph_keys}
if (
    (audit["path"], audit["transport"], audit["activation_elements"], audit["activation_dtype"])
    != ("mr_v100_existing_tuner", "native_nccl", activation_elements, "torch.float16")
    or observed != {"forward": 32, "backward": 36}
):
    raise RuntimeError(f"The saved audit does not match the four-layer MR-V100 TP2 training: {audit}")

original_tune = tuner.CriusParallelTuner.tune
original_profile = tuner.CriusDistProfiler.profile


def tune_with_corrected_rules(self, *args, **kwargs):
    rules = tuner.global_configs.comm_op_insert_rules
    forward_key = "all_reduce:tp:forward"
    backward_key = "all_reduce:tp:backward"
    forward, backward = rules[forward_key], rules[backward_key]
    original = (forward["after_nodes"], backward["skip_first_n"], backward["interval"])
    if original == (["matmul"], 0, 2):
        return original_tune(self, *args, **kwargs)
    if original != (["contiguous"], 4, 4):
        raise RuntimeError(f"Unexpected original TP communication rules: {original}")
    with patch.dict(rules, {
        forward_key: {**forward, "after_nodes": ["matmul"]},
        backward_key: {**backward, "skip_first_n": 0, "interval": 2},
    }):
        return original_tune(self, *args, **kwargs)


def shape_dims(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from shape_dims(item)
    else:
        yield int(value)


def activation_reductions(graph):
    return [
        node for node in graph.nodes
        if node.layer_type == "all_reduce" and getattr(node, "node_parallelism", None) == "tp"
        and math.prod(shape_dims(node.input_shapes)) == activation_elements
    ]


def check_scored_collectives(self, *args, **kwargs):
    plan = kwargs["parallelism_plan"]
    if plan.tensor_parallel_degree != 2 or kwargs.get("only_forward", False):
        return original_profile(self, *args, **kwargs)
    if (
        (plan.pipeline_parallel_degree, plan.data_parallel_degree, plan.num_microbatches) != (1, 1, 4)
        or tuple(plan.pipeline_num_layers_per_stage) != (4,)
    ):
        raise RuntimeError("The count check requires the four-layer Test 5 TP2 layout.")

    generated = {phase: len(activation_reductions(kwargs[key])) for phase, key in graph_keys.items()}
    score = original_profile(self, *args, **kwargs)
    profile_key = f"all_reduce__n1__gs2__d{activation_elements}"
    profile_ms = float(self._profiled_data[profile_key]["latency_ms"])
    if not 0 < profile_ms < math.inf or score is None or not 0 < score < math.inf:
        raise RuntimeError(f"Invalid TP2 profiling or score: {profile_key}={profile_ms}, score={score}")

    microbatches = plan.num_microbatches
    report = {"activation_elements": activation_elements, "profile_all_reduce_ms": profile_ms}
    for phase, key in graph_keys.items():
        nodes = activation_reductions(kwargs[key])
        latencies = [node.latency for node in nodes]
        expected = observed[phase]
        if (
            generated[phase] * microbatches != expected or len(nodes) * microbatches != expected
            or any(latency is None or not math.isclose(latency, profile_ms) for latency in latencies)
        ):
            raise RuntimeError(
                f"{phase}: expected {expected} TP reductions/step at {profile_ms} ms each, "
                f"got {generated[phase]} nodes/microbatch before scoring and latencies {latencies}"
            )
        report[phase] = {
            "calls_per_microbatch": len(nodes),
            "graph_calls_per_step": generated[phase] * microbatches,
            "calls_per_step": len(nodes) * microbatches,
            "observed_calls_per_step_per_rank": expected,
            "previous_scored_calls_per_step": audit_phases[phase]["scored_calls_per_step"],
            "charged_ms_per_step": float(sum(latencies) * microbatches),
        }
    report["added_tp_activation_ms_per_step"] = profile_ms * sum(
        report[phase]["calls_per_step"] - report[phase]["previous_scored_calls_per_step"]
        for phase in graph_keys
    )
    (output / "tp-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("TEST5_MR_TP_RULES_COUNTS", json.dumps(report), flush=True)
    return score


with (
    patch.object(tuner.CriusParallelTuner, "tune", tune_with_corrected_rules),
    patch.object(tuner.CriusDistProfiler, "profile", check_scored_collectives),
):
    tuner.main()
