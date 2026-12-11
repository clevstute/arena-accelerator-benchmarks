#!/usr/bin/env bash
# Run on cpu-04 and cpu-07 with the existing MLU580 Test 5 environments.
set -eo pipefail

case "$(hostname -s)" in
    cpu-04) rank=0; trial="$HOME/arena-mlu-pt24.1dAFHZ" ;;
    cpu-07) rank=1; trial="$HOME/arena-mlu-pt24-cpu07" ;;
    *) printf '%s\n' 'Run this script on cpu-04 and cpu-07.' >&2; exit 2 ;;
esac
repo="$trial/arena-mlu-train-smoke/crius-torch"
profile="$trial/arena-mlu-dual-tuning/mlu580-dual-profile.pkl"
for path in "$trial/.venv/bin/python" "$repo/scripts/bench_megatron.py" "$repo/scripts/bench_parallel_tuner.py"; do
    [[ -s "$path" ]] || { printf 'Missing input: %s\n' "$path" >&2; exit 1; }
done
if [[ "$rank" == 0 && ! -s "$profile" ]]; then
    printf 'Missing original dual-node offline profile: %s\n' "$profile" >&2
    exit 1
fi
source "$trial/.venv/bin/activate"
set -u
export NEUWARE_HOME=/usr/local/neuware
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GLOO_SOCKET_IFNAME=enp3s0f0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$repo"

output=$(mktemp -d "$trial/arena-mlu-profile-audit.XXXXXX")
printf 'TEST5_MLU_PROFILE_AUDIT_DIR rank=%s %s\n' "$rank" "$output"
cat > "$output/audit.py" <<'PY_AUDIT'
"""Count TP activation all-reduces in the original MLU580 Test 5."""

import json
import math
import runpy
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
SHAPE = (256, 2, 4096)
ELEMENTS = math.prod(SHAPE)
DTYPE = "torch.float16"
PHASES = ("forward", "backward")
KINDS = (*PHASES, "vocab_loss", "outside_tp_hooks")
WARMUP, TIMED, MICROBATCHES = 2, 5, 4
PROFILE_KEY = f"all_reduce__n2__gs2__d{ELEMENTS}"


def write_json(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def dimensions(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from dimensions(item)
    else:
        yield int(value)


def graph_reductions(graph):
    rows = []
    for index, node in enumerate(graph.nodes):
        if node.layer_type != "all_reduce" or getattr(node, "node_parallelism", None) != "tp":
            continue
        shape = list(dimensions(node.input_shapes))
        if not shape or min(shape) < 1:
            raise RuntimeError(f"Invalid TP all_reduce shape at graph node {index}: {shape}")
        latency = getattr(node, "latency", None)
        rows.append({
            "node_index": index,
            "shape": shape,
            "elements": math.prod(shape),
            "stage": int(node.stage_index) if node.stage_index is not None else None,
            "latency_ms": float(latency) if latency is not None and math.isfinite(latency) else None,
        })
    return rows


def audit_score():
    import torch
    from crius.core.profiler import CriusDistProfiler
    from crius.global_envs import global_configs

    global_configs.per_device_memory_capacity_in_gb = (
        torch.mlu.get_device_properties(0).total_memory / 1024**3
    )
    entry = Path("scripts/bench_parallel_tuner.py").resolve()
    one_node = "    global_configs.num_nodes = 1\n"
    source = entry.read_text()
    if source.count(one_node) != 1:
        raise RuntimeError(f"Unexpected topology setting in {entry}.")
    source = source.replace(one_node, "    global_configs.num_nodes = 2\n")
    original = CriusDistProfiler.profile

    @wraps(original)
    def observe(self, *args, **kwargs):
        plan = kwargs["parallelism_plan"]
        degrees = (plan.tensor_parallel_degree, plan.pipeline_parallel_degree, plan.data_parallel_degree)
        if degrees != (2, 1, 1) or kwargs.get("only_forward", False):
            return original(self, *args, **kwargs)
        if plan.num_microbatches != MICROBATCHES or plan.comm_data_type != torch.float16:
            raise RuntimeError("The tuner TP2 plan differs from the original FP16 workload.")
        graphs = {"forward": kwargs["graph"], "backward": kwargs["bw_graph"]}
        generated = {phase: graph_reductions(graph) for phase, graph in graphs.items()}
        estimate = float(original(self, *args, **kwargs))
        if not 0 < estimate < math.inf:
            raise RuntimeError(f"Invalid TP2 score: {estimate}")
        latency = float(self._profiled_data[PROFILE_KEY]["latency_ms"])
        if not 0 < latency < math.inf:
            raise RuntimeError(f"Invalid stored latency for {PROFILE_KEY}: {latency}")
        write_json("score.json", {
            "profile_key": PROFILE_KEY,
            "stored_all_reduce_ms": latency,
            "tp2_forward_backward_estimate_ms": estimate,
            "generated": generated,
            "scored": {phase: graph_reductions(graph) for phase, graph in graphs.items()},
        })
        return estimate

    sys.argv[0] = str(entry)
    try:
        with patch.object(CriusDistProfiler, "profile", observe):
            exec(compile(source, str(entry), "exec"), {"__name__": "__main__", "__file__": str(entry)})
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def trace_schedule(schedule, layers, dist):
    @wraps(schedule)
    def traced(*args, **kwargs):
        logical, collectives = Counter(), Counter()
        active_site = None
        native_reduce, native_all_reduce = layers._reduce, dist.all_reduce

        def key(phase, site, tensor):
            return (phase, site, tuple(tensor.shape), tensor.numel(), str(tensor.dtype))

        @wraps(native_reduce)
        def layer_reduce(tensor, *reduce_args, **reduce_kwargs):
            nonlocal active_site
            caller = sys._getframe(1)
            phase = caller.f_code.co_name
            site = f"{caller.f_globals['__name__']}.{phase}:{caller.f_lineno}"
            previous, active_site = active_site, (phase, site)
            logical[key(phase, site, tensor)] += 1
            try:
                return native_reduce(tensor, *reduce_args, **reduce_kwargs)
            finally:
                active_site = previous

        @wraps(native_all_reduce)
        def all_reduce(tensor, *reduce_args, **reduce_kwargs):
            if tensor.device.type == "mlu":
                if active_site is None:
                    caller = sys._getframe(1)
                    module = caller.f_globals.get("__name__", "")
                    phase = "vocab_loss" if module.endswith(".cross_entropy") else "other"
                    site = f"{module}.{caller.f_code.co_name}:{caller.f_lineno}"
                else:
                    phase, site = active_site
                collectives[key(phase, site, tensor)] += 1
            return native_all_reduce(tensor, *reduce_args, **reduce_kwargs)

        with patch.object(layers, "_reduce", layer_reduce), patch.object(dist, "all_reduce", all_reduce):
            result = schedule(*args, **kwargs)
        if any(item[0] not in PHASES for item in logical):
            raise RuntimeError(f"An activation TP helper call could not be assigned to a phase: {logical}")
        observed = Counter({item: count for item, count in collectives.items() if item[0] in PHASES})
        if logical != observed:
            raise RuntimeError(f"TP helper counts differ from MLU all_reduce counts: {logical} vs {observed}")
        rows = [
            {"phase": phase, "site": site, "shape": shape, "elements": elements, "dtype": dtype, "calls": count}
            for (phase, site, shape, elements, dtype), count in sorted(collectives.items())
        ]
        return result, rows

    return traced


def step_counts(rows):
    counts = Counter()
    for row in rows:
        phase = row["phase"]
        if phase == "vocab_loss":
            counts["vocab_loss"] += row["calls"]
        if (row["elements"], row["dtype"]) == (ELEMENTS, DTYPE):
            counts[phase if phase in PHASES else "outside_tp_hooks"] += row["calls"]
    return [counts[kind] for kind in KINDS]


def audit_training():
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from crius.train_backend.megatron import layers
    from crius.train_backend.megatron.training import trainer, utils

    class AuditedTrainer(trainer.Trainer):
        def _init_forward_backward_func(self):
            super()._init_forward_backward_func()
            record_step = trace_schedule(self.forward_backward_func, layers, dist)
            self.audit_steps = []

            def run_step(*args, **kwargs):
                result, rows = record_step(*args, **kwargs)
                self.audit_steps.append(rows)
                return result

            self.forward_backward_func = run_step

        def train(self, metric_types=()):
            config = self.megatron_config
            tp_group = parallel_state.get_tensor_model_parallel_group()
            if str(dist.get_backend(tp_group)) != "cncl" or dist.get_world_size(tp_group) != 2:
                raise RuntimeError("Expected the cross-node two-rank CNCL tensor-parallel group.")
            start_samples = self.opt_param_scheduler.num_steps
            losses, latency = super().train(metric_types=["train_step"])
            steps = WARMUP + TIMED
            valid = (
                len(losses) == len(self.audit_steps) == steps
                and self.opt_param_scheduler.num_steps - start_samples == steps * config.global_batch_size
                and all(
                    batch and len(batch) == MICROBATCHES
                    and all(math.isfinite(entry["lm loss"].item()) for entry in batch)
                    for batch in losses
                )
            )
            rank = dist.get_rank()
            timed_steps = self.audit_steps[WARMUP:]
            write_json(f"training-rank-{rank}.json", {"rank": rank, "timed_steps": timed_steps})
            passed = torch.tensor([float(valid)], device="mlu:0")
            dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=tp_group)
            if passed.item() != 1:
                raise RuntimeError("At least one rank failed the loss, step count, or optimizer update check.")

            # Each rank contributes only its own row. This reduction runs after tracing.
            rank_counts = torch.zeros((2, TIMED, len(KINDS)), device="mlu:0", dtype=torch.float32)
            rank_counts[rank].copy_(
                torch.tensor([step_counts(rows) for rows in timed_steps], dtype=torch.float32)
            )
            dist.all_reduce(rank_counts, group=tp_group)
            gathered = rank_counts.cpu().to(dtype=torch.int32).tolist()
            write_json("runtime-counts.json", gathered)
            print(f"TEST5_MLU_PROFILE_AUDIT_RANK rank={rank} columns={KINDS} counts={gathered[rank]}", flush=True)
            return losses, latency

    optimizer_factory = utils.get_optimizer_and_scheduler

    def fixed_loss_scale(*args, **kwargs):
        kwargs["loss_scale"] = 1.0
        return optimizer_factory(*args, **kwargs)

    torch.manual_seed(1234)
    try:
        with (
            patch.object(utils, "get_optimizer_and_scheduler", fixed_loss_scale),
            patch.object(trainer, "Trainer", AuditedTrainer),
            patch.object(trainer, "time", SimpleNamespace(sleep=lambda seconds: None)),
        ):
            runpy.run_path("scripts/bench_megatron.py", run_name="__main__")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def summarize():
    score = json.loads((OUT / "score.json").read_text())
    by_rank = json.loads((OUT / "runtime-counts.json").read_text())
    phases = {}
    for index, phase in enumerate(PHASES):
        observed = [step[index] for rank_steps in by_rank for step in rank_steps]
        if len(observed) != 2 * TIMED or len(set(observed)) != 1:
            raise RuntimeError(f"Inconsistent {phase} counts over two ranks and {TIMED} steps: {observed}")
        generated = [row for row in score["generated"][phase] if row["elements"] == ELEMENTS]
        charged = [
            row for row in score["scored"][phase]
            if row["elements"] == ELEMENTS and row["stage"] == 0 and (row["latency_ms"] or 0) > 0
        ]
        scored = len(charged) * MICROBATCHES
        phases[phase] = {
            "graph_calls_per_step": len(generated) * MICROBATCHES,
            "scored_calls_per_step": scored,
            "observed_calls_per_step_per_rank": observed[0],
            "observed_minus_scored": observed[0] - scored,
            "scored_all_reduce_ms_per_step": MICROBATCHES * sum(row["latency_ms"] for row in charged),
        }
    if not sum(row["observed_calls_per_step_per_rank"] for row in phases.values()):
        raise RuntimeError("No matching FP16 TP activation all-reduces observed in TP2.")
    count_gap = sum(row["observed_minus_scored"] for row in phases.values())
    profile_ms = score["stored_all_reduce_ms"]
    report = {
        "transport": "cross_node_cncl",
        "tp_pp_dp": [2, 1, 1],
        "activation_shape": SHAPE,
        "activation_elements": ELEMENTS,
        "activation_dtype": DTYPE,
        "warmup_steps": WARMUP,
        "observed_steps": TIMED,
        "microbatches_per_step": MICROBATCHES,
        "count_columns": KINDS,
        "counts_by_rank_and_step": by_rank,
        "profile_key": score["profile_key"],
        "stored_all_reduce_ms": profile_ms,
        "phases": phases,
        "observed_vocab_all_reduce_calls_per_step_per_rank": sorted({step[2] for rank_steps in by_rank for step in rank_steps}),
        "same_size_calls_outside_tp_hooks_per_step_per_rank": sorted({step[3] for rank_steps in by_rank for step in rank_steps}),
        "count_gap_per_step": count_gap,
        "count_gap_times_stored_all_reduce_ms": count_gap * profile_ms,
        "tp2_forward_backward_estimate_ms": score["tp2_forward_backward_estimate_ms"],
    }
    write_json("audit-summary.json", report)
    print("TEST5_MLU_PROFILE_AUDIT", json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    action = sys.argv.pop(1)
    if action == "summarize":
        summarize()
    else:
        import torch_mlu.utils.gpu_migration
        from torch.distributed.elastic.multiprocessing.errors import record

        record({"train": audit_training, "score": audit_score}[action])()
PY_AUDIT

run_logged() {
    local log=$1 status
    shift
    printf 'TEST5_MLU_PROFILE_AUDIT_STAGE %s\n' "$log"
    "$@" > "$log" 2>&1 || {
        status=$?
        tail -n 100 "$log" >&2
        return "$status"
    }
}

launcher=(python -u -m torch.distributed.run --max-restarts=0)
workload=(
    --batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
    --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4
)
port="${ARENA_MLU_AUDIT_PORT:-29654}"

run_logged "$output/train.log" timeout -k 15s 900s \
    "${launcher[@]}" --nnodes=2 --nproc-per-node=1 --node-rank="$rank" \
    --master-addr=10.2.64.4 --master-port="$port" --rdzv-conf=timeout=180 \
    "$output/audit.py" train --num-nodes 2 --tp-degree 2 --pp-degree 1 --dp-degree 1 \
    --num-iters 7 "${workload[@]}"
grep '^TEST5_MLU_PROFILE_AUDIT_RANK ' "$output/train.log"

if [[ "$rank" == 0 ]]; then
    run_logged "$output/tuner.log" timeout -k 15s 900s \
        "${launcher[@]}" --standalone --nproc-per-node=1 \
        "$output/audit.py" score --num-mlus 1 "${workload[@]}" --profiled-data-path "$profile"
    if [[ ! -s "$output/score.json" ]]; then
        printf 'Tuner did not score the TP2 candidate. See %s/tuner.log\n' "$output" >&2
        exit 1
    fi
    python -u "$output/audit.py" summarize
fi
