#!/usr/bin/env bash
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$test_dir/../.." && pwd -P)
source "$repo_dir/scripts/node-config.sh"
mkdir -p -- "$arena_mr_trial_dir"

if (( $# > 1 )); then
  printf 'Usage: bash %s [completed MR-V100 TP rules run]\n' "${0##*/}" >&2
  exit 2
fi
previous=${1:-}
if [[ -z "$previous" ]]; then
  for summary in "$HOME"/arena-iluvatar-test5-4layer-tp-rules.*/summary.json; do
    [[ -s "$summary" ]] || continue
    if [[ -z "$previous" || "$summary" -nt "$previous/summary.json" ]]; then
      previous=${summary%/*}
    fi
  done
fi
if [[ -z "$previous" ]]; then
  printf 'Missing completed MR-V100 TP rules run. Pass its output directory as the first argument.\n' >&2
  exit 1
fi
previous=$(cd -- "$previous" && pwd -P)
inputs=(verify_rule_scores.py arena_mr_vocab_tune.py arena_mr_vocab_train.py mr-v100-profile.pkl
  vocab-communication.json previous-audit.json source-directory.txt profile-source.txt summary.json)
for name in "${inputs[@]}"; do
  if [[ ! -s "$previous/$name" ]]; then
    printf 'Missing input: %s\n' "$previous/$name" >&2
    exit 1
  fi
done

run_dir=$(<"$previous/source-directory.txt")
if [[ ! -f "$run_dir/crius-torch/scripts/bench_megatron.py" ||
      ! -f "$run_dir/crius-torch/scripts/bench_parallel_tuner.py" ]]; then
  printf 'Missing Crius training or tuner source in %s\n' "$run_dir" >&2
  exit 1
fi

output=$(mktemp -d "$arena_mr_trial_dir/arena-iluvatar-test5-stage-diagnosis.XXXXXX")
output=$(cd -- "$output" && pwd -P)
printf 'TEST5_MR_STAGE_DIAG_DIR %s\nTEST5_MR_STAGE_DIAG_SOURCE %s\n' "$output" "$previous"
for name in "${inputs[@]}"; do
  [[ "$name" == summary.json ]] && continue
  cp -- "$previous/$name" "$output/"
done
cp -- "$previous/summary.json" "$output/tp-rules-summary.json"

cat > "$output/arena_mr_stage_diag.py" <<'PY_DIAG'
import inspect
import json
import math
import os
import runpy
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import partial, wraps
from numbers import Real
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
CASES = {"tp2": ((2, 1, 1), (4,)), "pp2_auto": ((1, 2, 1), (3, 1))}
PHASES = ("forward", "backward")


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def finite(value):
    return float(value) if isinstance(value, Real) and math.isfinite(value) else None


def json_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        return finite(value)
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if value is None or isinstance(value, str):
        return value
    return repr(value)


def score():
    import arena_mr_vocab_tune as tuner

    profiler = tuner.CriusDistProfiler
    estimate = profiler._model_e2e_pipeline_latency_with_oom_check
    profile = profiler.profile
    all_scores = {case: {"model_calls": []} for case in CASES}
    case_by_layout = {layout: case for case, layout in CASES.items()}
    (OUT / "pipeline-model-source.txt").write_text(inspect.getsource(estimate), encoding="utf-8")

    def model(self, stages, grad_sync, p2p, parallelism_plan, only_forward=False):
        result = estimate(self, stages, grad_sync, p2p, parallelism_plan, only_forward)
        case = case_by_layout.get(tuner.layout_key(parallelism_plan))
        if case is not None and not only_forward:
            all_scores[case]["model_calls"].append({
                "stage_inputs": json_value(stages), "p2p_input": json_value(p2p),
                "grad_sync_input": json_value(grad_sync), "score_ms": finite(result),
                "overlap_p2p": getattr(parallelism_plan, "pipeline_overlap_p2p_comm", None),
            })
        return result

    def profile_graph(self, *args, **kwargs):
        result = profile(self, *args, **kwargs)
        plan = kwargs["parallelism_plan"]
        case = case_by_layout.get(tuner.layout_key(plan))
        if case is None or kwargs.get("only_forward", False):
            return result
        nodes = {}
        totals = {}
        for phase, key in zip(PHASES, ("graph", "bw_graph"), strict=True):
            rows = []
            groups = defaultdict(lambda: {"priced_ms_per_microbatch": 0.0, "unpriced_nodes": 0, "nodes": 0})
            for node in kwargs[key].nodes:
                stage = getattr(node, "stage_index", None)
                latency = finite(getattr(node, "latency", None))
                row = groups[str(stage)]
                row["nodes"] += 1
                if latency is None:
                    row["unpriced_nodes"] += 1
                else:
                    row["priced_ms_per_microbatch"] += latency
                rows.append({
                    "stage_index": json_value(stage), "op": str(getattr(node, "layer_type", "")),
                    "parallelism": str(getattr(node, "node_parallelism", "")),
                    "target": str(getattr(node, "target", "")),
                    "input_shapes": json_value(getattr(node, "input_shapes", None)), "latency_ms": latency,
                })
            nodes[phase] = rows
            totals[phase] = dict(groups)
        write(f"estimated-nodes-{case}.json", nodes)
        all_scores[case].update(graph_node_totals=totals, estimated_forward_backward_ms=finite(result))
        return result

    try:
        with patch.object(profiler, "_model_e2e_pipeline_latency_with_oom_check", model), patch.object(
            profiler, "profile", profile_graph
        ):
            runpy.run_path(str(OUT / "verify_rule_scores.py"), run_name="__main__")
    finally:
        write("estimates.json", all_scores)


def train():
    import torch
    import arena_mr_vocab_train as bench
    from megatron.core.pipeline_parallel import p2p_communication, schedules

    rank = int(os.environ["RANK"])

    class TracedTrainer(bench.TimedTrainer):
        pending = None

        def wrap_span(self, name, original, cuda=True, describe=None):
            @wraps(original)
            def wrapped(*args, **kwargs):
                if self.pending is None:
                    return original(*args, **kwargs)
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if cuda else None
                item = {"name": name, "host_start_ns": monotonic_ns()}
                if events is not None:
                    events[0].record()
                try:
                    return original(*args, **kwargs)
                finally:
                    if events is not None:
                        events[1].record()
                    item["host_end_ns"] = monotonic_ns()
                    if describe is not None:
                        item.update(describe(*args, **kwargs))
                    self.pending.append((item, events))
            return wrapped

        def _init_forward_backward_func(self, *args, **kwargs):
            super()._init_forward_backward_func(*args, **kwargs)
            schedule = self.forward_backward_func
            native = inspect.unwrap(schedule)
            while isinstance(native, partial):
                native = inspect.unwrap(native.func)
            triggers = {"forward_step": "forward", "backward_step": "backward"}
            namespace = getattr(native, "__globals__", {})
            if not all(callable(namespace.get(name)) for name in triggers):
                namespace = vars(schedules)
            missing = [name for name in triggers if not callable(namespace.get(name))]
            if missing:
                raise RuntimeError(f"Cannot trace the training schedule; missing schedule hooks {missing}")
            functions = {name: self.wrap_span(phase, namespace[name]) for name, phase in triggers.items()}
            p2p_module = namespace.get("p2p_communication", p2p_communication)

            def operation_info(ops):
                return {"operations": [{
                    "op": operation.op.__name__, "peer": int(operation.peer),
                    "shape": list(operation.tensor.shape), "dtype": str(operation.tensor.dtype),
                    "bytes": operation.tensor.numel() * operation.tensor.element_size(),
                } for operation in ops]}

            @wraps(schedule)
            def traced_schedule(*args, **kwargs):
                if self.pending is None:
                    return schedule(*args, **kwargs)
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(namespace, functions))
                    if self.run.degrees[1] > 1:
                        communicate = getattr(p2p_module, "_communicate", None)
                        if callable(communicate):
                            stack.enter_context(patch.object(
                                p2p_module, "_communicate", self.wrap_span("p2p_communicate", communicate),
                            ))
                        stack.enter_context(patch.object(bench.dist, "batch_isend_irecv", self.wrap_span(
                            "p2p_submit", bench.dist.batch_isend_irecv, cuda=False, describe=operation_info,
                        )))
                    return self.wrap_span("schedule", schedule)(*args, **kwargs)

            self.forward_backward_func = traced_schedule

        def train_step(self):
            if len(self.timings) < bench.WARMUP:
                return super().train_step()
            self.pending = []
            try:
                result = super().train_step()
                # TimedTrainer has already synchronized the device at the end of this step.
                spans = []
                for item, events in self.pending:
                    if events is not None:
                        item["cuda_stream_span_ms"] = float(events[0].elapsed_time(events[1]))
                    spans.append(item)
                self.trace.append(sorted(spans, key=lambda item: item["host_start_ns"]))
                return result
            finally:
                self.pending = None

        def train(self, metric_types=()):
            self.trace = []
            model = self.check_workload()
            stage = bench.parallel_state.get_pipeline_model_parallel_rank()
            with ExitStack() as stack:
                stack.enter_context(patch.object(model, "forward", self.wrap_span("model_forward", model.forward)))
                if model.post_process:
                    output_layer = model.output_layer
                    stack.enter_context(patch.object(output_layer, "forward", self.wrap_span(
                        "output_head_forward", output_layer.forward,
                    )))
                    stack.enter_context(patch.object(model, "compute_language_model_loss", self.wrap_span(
                        "loss_forward", model.compute_language_model_loss,
                    )))
                result = super().train(metric_types=metric_types)
            write(f"trace-{self.run.label}-rank{rank}.json", {
                "rank": rank, "stage": stage, "post_process": bool(model.post_process),
                "config": {name: getattr(self.megatron_config, name, None) for name in (
                    "batch_p2p_comm", "batch_p2p_sync", "overlap_p2p_comm",
                )},
                "steps": self.trace,
            })
            for spans in self.trace:
                counts = {phase: sum(item["name"] == phase for item in spans) for phase in PHASES}
                if any(value != bench.MICROBATCHES for value in counts.values()):
                    raise RuntimeError(f"Unexpected {self.run.label} rank {rank} microbatch coverage: {counts}")
            if len(self.trace) != bench.TIMED:
                raise RuntimeError(f"Unexpected {self.run.label} rank {rank} step coverage: {len(self.trace)}")
            return result

    with patch.object(bench, "TimedTrainer", TracedTrainer):
        bench.main()


def summarize_rank(trace):
    totals = defaultdict(list)
    for spans in trace["steps"]:
        step = defaultdict(lambda: [0, 0.0, 0.0, 0])
        for item in spans:
            total = step[item["name"]]
            total[0] += 1
            total[1] += (item["host_end_ns"] - item["host_start_ns"]) / 1e6
            if "cuda_stream_span_ms" in item:
                total[2] += item["cuda_stream_span_ms"]
                total[3] += 1
        for name, row in step.items():
            totals[name].append(row)
    return {name: {
        "calls_per_step": round(sum(row[0] for row in rows) / len(trace["steps"]), 3),
        "host_ms_per_call": round(sum(row[1] for row in rows) / sum(row[0] for row in rows), 3),
        "cuda_span_ms_per_call": (round(sum(row[2] for row in rows) / sum(row[3] for row in rows), 3)
                                  if any(row[3] for row in rows) else None),
    } for name, rows in sorted(totals.items())}


def report():
    baseline = read("tp-rules-summary.json")
    estimates = read("estimates.json")
    counts = read("tp-counts.json")
    if tuple(counts[phase]["calls_per_step"] for phase in PHASES) != (32, 36):
        raise RuntimeError("The original TP correction is missing from this score.")
    for case in CASES:
        price = estimates[case]
        if not price["model_calls"] or not price.get("estimated_forward_backward_ms"):
            raise RuntimeError(f"Missing estimator observations for {case}")
        traces = [read(f"trace-{case}-rank{rank}.json") for rank in (0, 1)]
        replay = read(f"timed-{case}.json")
        if replay["optimizer_updates"] != 7 or len(replay["forward_backward_seconds"]) != 5:
            raise RuntimeError(f"Incomplete measured run for {case}")
        span_count = sum(item["name"] == "p2p_submit" for trace in traces for step in trace["steps"] for item in step)
        if case == "pp2_auto" and span_count == 0:
            raise RuntimeError("No PP2 communication launches captured.")
        origin = min(item["host_start_ns"] for trace in traces for step in trace["steps"] for item in step)
        timeline = []
        ranks = []
        for trace in traces:
            rank, stage = trace["rank"], trace["stage"]
            timeline.append({"name": "process_name", "ph": "M", "pid": rank, "tid": 0,
                             "args": {"name": f"rank {rank}, pipeline stage {stage}"}})
            for step, spans in enumerate(trace["steps"], 1):
                for item in spans:
                    timeline.append({
                        "name": item["name"], "ph": "X", "pid": rank, "tid": 0,
                        "ts": (item["host_start_ns"] - origin) / 1000,
                        "dur": (item["host_end_ns"] - item["host_start_ns"]) / 1000,
                        "args": {"timed_step": step, **{
                            key: item[key] for key in ("cuda_stream_span_ms", "operations") if key in item
                        }},
                    })
            ranks.append({"rank": rank, "stage": stage, "config": trace["config"],
                          "runtime_spans": summarize_rank(trace)})
        write(f"timeline-{case}.json", {"traceEvents": timeline, "displayTimeUnit": "ms"})
        reference = next(plan for plan in baseline["candidate_scores"] if plan["case"] == case)
        report_row = {
            "case": case, "stage_layers": replay["stage_layers"],
            "previous_score_ms": reference["estimated_forward_backward_ms"],
            "score_ms": price["estimated_forward_backward_ms"],
            "estimator_stage_inputs": price["model_calls"][-1],
            "estimated_graph_node_totals": price["graph_node_totals"],
            "previous_uninstrumented_fb_ms": baseline["measurements"][case]["forward_backward_ms"],
            "traced_fb_ms": mean(replay["forward_backward_seconds"]) * 1000,
            "ranks": ranks,
        }
        write(f"diagnosis-{case}.json", report_row)
        print("TEST5_MR_STAGE_DIAG_RESULT", json.dumps(report_row, allow_nan=False), flush=True)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    {"score": score, "train": train, "report": report}[mode]()
PY_DIAG

arena_mr_docker_options
docker run "${docker_options[@]}" \
  --mount "type=bind,source=$run_dir,target=/workspace/arena,readonly" \
  --mount "type=bind,source=$output,target=/workspace/test5-results" \
  -w /workspace/arena/crius-torch \
  "$arena_mr_image" bash -s <<'CONTAINER' 2>&1 | tee "$output/run.log"
set -euo pipefail
export LD_LIBRARY_PATH="/opt/arena-corex-driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/tmp/arena-python:/workspace/arena/crius-torch:/workspace/arena/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export ARENA_MR_VOCAB_OUTPUT=/workspace/test5-results
results=$ARENA_MR_VOCAB_OUTPUT
python3 -m pip install --disable-pip-version-check --timeout 20 --retries 1 \
  --only-binary=:all: --no-deps --target /tmp/arena-python sentencepiece==0.2.1

workload=(
  --batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
  --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4
)
timeout -k 15s 900s python3 -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=1 "$results/arena_mr_stage_diag.py" score \
  --num-mlus 2 "${workload[@]}" --profiled-data-path "$results/mr-v100-profile.pkl"

python3 - "$results" <<'PY_PLANS'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
reference = json.loads((out / "tp-rules-summary.json").read_text(encoding="utf-8"))
expected = {"tp2": ([2, 1, 1], [4]), "pp2_auto": ([1, 2, 1], [3, 1])}
for case, (degrees, layers) in expected.items():
    observed = reference["measurements"][case]
    if (observed["tp_pp_dp"], observed["stage_layers"]) != (degrees, layers):
        raise RuntimeError(f"The previous timings do not match {case}.")
    (out / f"plan-{case}.json").write_text(json.dumps({
        "case": case, "tp_pp_dp": degrees, "stage_layers": layers, "sequence_length": 256,
    }) + "\n", encoding="utf-8")
PY_PLANS

for case in tp2 pp2_auto; do
  printf 'TEST5_MR_STAGE_DIAG_REPLAY %s\n' "$case"
  timeout -k 15s 900s python3 -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=2 "$results/arena_mr_stage_diag.py" train \
    timed "$case" 1 "$results/plan-$case.json" "$results/timed-$case.json" --num-nodes 1 "${workload[@]}"
done
python3 -u "$results/arena_mr_stage_diag.py" report
CONTAINER
