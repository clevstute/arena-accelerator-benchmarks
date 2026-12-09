#!/usr/bin/env bash
# Audit the existing MR-V100 Test 5 graph and the TP=2 training replay.
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$test_dir/../.." && pwd -P)
source "$repo_dir/scripts/node-config.sh"
mkdir -p -- "$arena_mr_trial_dir"

if (( $# != 2 )); then
  printf '用法 %s FOUR_LAYER_RUN ADAPTED_SOURCE_DIR\n' "${0##*/}" >&2
  exit 2
fi

runner="$repo_dir/scripts/arena-iluvatar-test5-4layer-vocab-cost.sh"
previous=$(cd -- "$1" && pwd -P)
run_dir=$(cd -- "$2" && pwd -P)
for path in "$runner" "$previous/summary.json" "$previous/vocab-communication.json" \
    "$run_dir/crius-torch/arena_mr_vocab_check.py"; do
  if [[ ! -s "$path" ]]; then
    printf 'Missing input: %s\n' "$path" >&2
    exit 1
  fi
done
for path in "$run_dir/crius-torch/scripts/bench_parallel_tuner.py" "$run_dir/crius-torch/scripts/bench_megatron.py"; do
  if [[ ! -f "$path" ]]; then
    printf 'Missing Crius entry point: %s\n' "$path" >&2
    exit 1
  fi
done

profile="$previous/profile-corex.pkl"
if [[ -s "$previous/profile-v6.pkl" && -s "$previous/profile-source.txt" ]]; then
  if [[ $(<"$previous/profile-source.txt") != fresh_mr_v100_seq256 ]]; then
    profile="$previous/profile-v6.pkl"
  fi
fi
if [[ ! -s "$profile" ]]; then
  printf 'Missing profile used by the completed run: %s\n' "$profile" >&2
  exit 1
fi

output=$(mktemp -d "$arena_mr_trial_dir/arena-iluvatar-test5-4layer-profile-audit.XXXXXX")
output=$(cd -- "$output" && pwd -P)
printf 'TEST5_MR_PROFILE_AUDIT_DIR %s\n' "$output"
printf 'TEST5_MR_PROFILE_AUDIT_SOURCE %s\nTEST5_MR_PROFILE_AUDIT_PROFILE %s\n' "$run_dir" "$profile"
printf '%s\n' "$run_dir" > "$output/source-directory.txt"
printf '%s\n' "$profile" > "$output/profile-source.txt"
cp -- "$previous/vocab-communication.json" "$output/"
cp -- "$profile" "$output/mr-v100-profile.pkl"

python3 - "$runner" "$output" <<'PY_EXTRACT'
import sys
from pathlib import Path

runner = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
output = Path(sys.argv[2])
for name, marker in (("tune", "PY_TUNE"), ("train", "PY_TRAIN")):
    filename = f"arena_mr_vocab_{name}.py"
    start_marker = f"cat > /tmp/{filename} <<'{marker}'"
    try:
        start = runner.index(start_marker) + 1
        end = runner.index(marker, start)
    except ValueError as error:
        raise SystemExit(f"Cannot extract {filename} from the original runner: {error}") from error
    source = "\n".join(runner[start:end]) + "\n"
    compile(source, filename, "exec")
    (output / filename).write_text(source, encoding="utf-8")
PY_EXTRACT

cat > "$output/audit.py" <<'PY_AUDIT'
import json
import math
import os
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
ELEMENTS = 256 * 2 * 4096
PHASES = ("forward", "backward")


def read_json(filename):
    return json.loads((OUT / filename).read_text(encoding="utf-8"))


def write_json(filename, payload):
    (OUT / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
        if not shape or any(dim <= 0 for dim in shape):
            raise RuntimeError(f"Unexpected shape for TP all_reduce node {index}: {shape}")
        latency = getattr(node, "latency", None)
        rows.append({
            "node_index": index,
            "shape": shape,
            "elements": math.prod(shape),
            "latency_ms": float(latency) if latency is not None and math.isfinite(latency) else None,
        })
    return rows


def audit_score():
    import arena_mr_vocab_tune as bench

    profiler = bench.CriusDistProfiler
    original = profiler.profile

    @wraps(original)
    def observe(self, *args, **kwargs):
        plan = kwargs["parallelism_plan"]
        layout = (plan.tensor_parallel_degree, plan.pipeline_parallel_degree, plan.data_parallel_degree)
        if layout != (2, 1, 1) or kwargs.get("only_forward", False):
            return original(self, *args, **kwargs)
        if plan.num_microbatches != 4 or tuple(plan.pipeline_num_layers_per_stage) != (4,):
            raise RuntimeError("Unexpected workload in the TP candidate.")
        graphs = {"forward": kwargs["graph"], "backward": kwargs["bw_graph"]}
        generated = {phase: graph_reductions(graph) for phase, graph in graphs.items()}
        result = original(self, *args, **kwargs)
        if result is None or not math.isfinite(result):
            return result
        scored = {phase: graph_reductions(graph) for phase, graph in graphs.items()}
        write_json("score.json", {
            "microbatches_per_step": plan.num_microbatches,
            "forward_backward_score_ms": float(result),
            "generated": generated,
            "scored": scored,
        })
        return result

    with patch.object(profiler, "profile", observe):
        bench.main()
    if not (OUT / "score.json").is_file():
        raise RuntimeError("The TP=2 candidate did not produce a finite score.")


def audit_training():
    import arena_mr_vocab_train as bench

    rank = int(os.environ["RANK"])
    steps = []

    class AuditedTrainer(bench.TimedTrainer):
        def _init_forward_backward_func(self):
            super()._init_forward_backward_func()
            schedule = self.forward_backward_func

            @wraps(schedule)
            def trace(*args, **kwargs):
                logical, collectives = Counter(), Counter()
                active_site = None
                native_reduce = bench.layers._reduce
                native_all_reduce = bench.dist.all_reduce

                @wraps(native_reduce)
                def layer_reduce(tensor, *reduce_args, **reduce_kwargs):
                    nonlocal active_site
                    caller = sys._getframe(1)
                    phase = caller.f_code.co_name
                    if phase not in PHASES:
                        phase = "unclassified_tp"
                    site = f"{caller.f_code.co_qualname}:{caller.f_lineno}"
                    active_site = (phase, site)
                    logical[(phase, site, tensor.numel(), str(tensor.dtype))] += 1
                    try:
                        return native_reduce(tensor, *reduce_args, **reduce_kwargs)
                    finally:
                        active_site = None

                @wraps(native_all_reduce)
                def all_reduce(tensor, *reduce_args, **reduce_kwargs):
                    if active_site is not None:
                        phase, site = active_site
                    else:
                        caller = sys._getframe(1)
                        module = caller.f_globals.get("__name__", "")
                        phase = "vocab_loss" if module.endswith(".cross_entropy") else "other"
                        site = f"{module}.{caller.f_code.co_qualname}:{caller.f_lineno}"
                    collectives[(phase, site, tensor.numel(), str(tensor.dtype))] += 1
                    return native_all_reduce(tensor, *reduce_args, **reduce_kwargs)

                with (
                    patch.object(bench.layers, "_reduce", layer_reduce),
                    patch.object(bench.dist, "all_reduce", all_reduce),
                ):
                    result = schedule(*args, **kwargs)
                steps.append((logical, collectives))
                return result

            self.forward_backward_func = trace

    with patch.object(bench, "TimedTrainer", AuditedTrainer):
        bench.main()
    if len(steps) != bench.WARMUP + bench.TIMED:
        raise RuntimeError(f"Rank {rank}: expected seven forward/backward schedules, got {len(steps)}.")
    rows = []
    for logical, collectives in steps[bench.WARMUP:]:
        if any(collectives[key] != count for key, count in logical.items()):
            raise RuntimeError(f"Rank {rank}: TP helper and dist.all_reduce counts differ: {logical}, {collectives}.")
        rows.append([
            {"phase": phase, "site": site, "elements": elements, "dtype": dtype, "calls": count}
            for (phase, site, elements, dtype), count in sorted(collectives.items())
        ])
    write_json(f"training-rank-{rank}.json", {"rank": rank, "timed_steps": rows})


def summarize():
    score = read_json("score.json")
    replay = read_json("tp2-replay.json")
    if replay["optimizer_updates"] != 7 or replay["tp_pp_dp"] != [2, 1, 1]:
        raise RuntimeError(f"Incomplete TP replay: {replay}")
    traces = [read_json(f"training-rank-{rank}.json")["timed_steps"] for rank in range(2)]
    target_steps = [[Counter() for _ in steps] for steps in traces]
    outside_tp = Counter()
    for rank, steps in enumerate(traces):
        for step_index, rows in enumerate(steps):
            for row in rows:
                if (row["elements"], row["dtype"]) != (ELEMENTS, "torch.float16"):
                    continue
                if row["phase"] in PHASES:
                    target_steps[rank][step_index][row["phase"]] += row["calls"]
                else:
                    outside_tp[(row["phase"], row["site"])] += row["calls"]
    if len(target_steps[0]) != 5 or target_steps[0] != target_steps[1]:
        raise RuntimeError(f"The two ranks do not agree: {target_steps}.")

    per_phase = {}
    for phase in PHASES:
        observed = [counts[phase] for counts in target_steps[0]]
        if len(set(observed)) != 1:
            raise RuntimeError(f"Unstable {phase} counts across steps: {observed}.")
        generated = sum(row["elements"] == ELEMENTS for row in score["generated"][phase])
        charged = sum(
            row["elements"] == ELEMENTS and row["latency_ms"] is not None and row["latency_ms"] > 0
            for row in score["scored"][phase]
        )
        microbatches = score["microbatches_per_step"]
        per_phase[phase] = {
            "graph_calls_per_step": generated * microbatches,
            "scored_calls_per_step": charged * microbatches,
            "observed_calls_per_step_per_rank": observed[0],
            "observed_minus_scored": observed[0] - charged * microbatches,
        }
    if not sum(row["observed_calls_per_step_per_rank"] for row in per_phase.values()):
        raise RuntimeError("No runtime TP activation calls matched the requested size and dtype. Inspect the rank traces.")
    if any(phase == "unclassified_tp" for phase, _ in outside_tp):
        raise RuntimeError("Some target TP calls could not be assigned to forward or backward. Inspect the rank traces.")
    result = {
        "path": "mr_v100_existing_tuner",
        "transport": "native_nccl",
        "activation_elements": ELEMENTS,
        "activation_dtype": "torch.float16",
        "phases": per_phase,
        "same_size_calls_outside_forward_backward_tp_hooks": [
            {"phase": phase, "site": site, "calls_over_two_ranks_and_five_steps": count}
            for (phase, site), count in sorted(outside_tp.items())
        ],
    }
    write_json("audit-summary.json", result)
    print("TEST5_MR_PROFILE_AUDIT", json.dumps(result), flush=True)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    {"score": audit_score, "train": audit_training, "summarize": summarize}[mode]()
PY_AUDIT

arena_mr_docker_options
docker run "${docker_options[@]}" \
  --mount "type=bind,source=$run_dir,target=/workspace/arena,readonly" \
  --mount "type=bind,source=$output,target=/workspace/test5-results" \
  -w /workspace/arena/crius-torch \
  "$arena_mr_image" bash -s <<'CONTAINER'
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
  --standalone --nnodes=1 --nproc-per-node=1 "$results/audit.py" score \
  --num-mlus 2 "${workload[@]}" --profiled-data-path "$results/mr-v100-profile.pkl" \
  2>&1 | tee "$results/tuner.log"

printf '%s\n' '{"case":"tp2","sequence_length":256,"tp_pp_dp":[2,1,1],"stage_layers":[4]}' > "$results/tp2-plan.json"
timeout -k 15s 900s python3 -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=2 "$results/audit.py" train \
  timed tp2 1 "$results/tp2-plan.json" "$results/tp2-replay.json" --num-nodes 1 "${workload[@]}" \
  2>&1 | tee "$results/train.log"
python3 -u "$results/audit.py" summarize
CONTAINER
