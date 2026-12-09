#!/usr/bin/env bash
# Re-run the MR-V100 Test 5 scorer with the S3000 TP insertion rules.
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$test_dir/../.." && pwd -P)
source "$repo_dir/scripts/node-config.sh"
mkdir -p -- "$arena_mr_trial_dir"

if (( $# != 2 )); then
  printf 'Usage: bash %s COMPLETED_FOUR_LAYER_RUN COMPLETED_PROFILE_AUDIT\n' "${0##*/}" >&2
  exit 2
fi

previous=$(cd -- "$1" && pwd -P)
audit=$(cd -- "$2" && pwd -P)
for input in "$previous/summary.json" "$previous/vocab-communication.json" \
  "$audit/arena_mr_vocab_tune.py" "$audit/arena_mr_vocab_train.py" \
  "$audit/mr-v100-profile.pkl" "$audit/vocab-communication.json" \
  "$audit/audit-summary.json" "$audit/score.json" \
  "$audit/source-directory.txt" "$audit/profile-source.txt"; do
  if [[ ! -s "$input" ]]; then
    printf 'Missing input: %s\n' "$input" >&2
    exit 1
  fi
done

run_dir=$(<"$audit/source-directory.txt")
for entry in scripts/bench_parallel_tuner.py scripts/bench_megatron.py arena_mr_vocab_check.py; do
  if [[ ! -f "$run_dir/crius-torch/$entry" ]]; then
    printf 'Missing Crius source: %s\n' "$run_dir/crius-torch/$entry" >&2
    exit 1
  fi
done
recorded_profile=$(<"$audit/profile-source.txt")
if ! cmp -s "$audit/mr-v100-profile.pkl" "$previous/${recorded_profile##*/}" ||
   ! cmp -s "$audit/vocab-communication.json" "$previous/vocab-communication.json"; then
  printf 'The supplied audit and benchmark must use matching profiling files.\n' >&2
  exit 1
fi

output=$(mktemp -d "$arena_mr_trial_dir/arena-iluvatar-test5-4layer-tp-rules.XXXXXX")
output=$(cd -- "$output" && pwd -P)
printf 'TEST5_MR_TP_RULES_DIR %s\n' "$output"
printf 'TEST5_MR_TP_RULES_SOURCE %s\n' "$run_dir"
cp -- "$audit/arena_mr_vocab_tune.py" "$audit/arena_mr_vocab_train.py" \
  "$audit/mr-v100-profile.pkl" "$audit/vocab-communication.json" \
  "$audit/source-directory.txt" "$audit/profile-source.txt" "$output/"
cp -- "$previous/summary.json" "$output/previous-summary.json"
cp -- "$audit/audit-summary.json" "$output/previous-audit.json"
cp -- "$audit/score.json" "$output/previous-score.json"

cp -- "$test_dir/verify_rule_scores.py" "$output/"

cat > "$output/compare_rule_scores.py" <<'PY_COMPARE'
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean


output = Path(sys.argv[1])
workload = sys.argv[2:]


def read(name):
    return json.loads((output / name).read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def layout(plan):
    return tuple(plan["tp_pp_dp"]), tuple(plan["stage_layers"])


def score(plan):
    value = plan["estimated_forward_backward_ms"]
    if value is None or not 0 < value < math.inf:
        raise RuntimeError(f"Invalid estimated time for {plan}")
    return value


def replay(plan):
    label = plan["case"]
    plan_path = output / f"{label}-plan.json"
    stats_path = output / f"{label}-measured.json"
    write(plan_path, {**plan, "sequence_length": 256})
    print(f"TEST5_MR_TP_RULES_REPLAY case={label}", flush=True)
    subprocess.run([
        "timeout", "-k", "15s", "900s", sys.executable, "-u", "-m", "torch.distributed.run",
        "--standalone", "--nnodes=1", "--nproc-per-node=2", str(output / "arena_mr_vocab_train.py"),
        "timed", label, "1", str(plan_path), str(stats_path), *workload,
    ], check=True)
    run = read(stats_path.name)
    full, forward_backward = run["step_seconds"], run["forward_backward_seconds"]
    if (
        (run["case"], run["round"], run["sequence_length"], run["tokens_per_step"], run["optimizer_updates"])
        != (label, 1, 256, 2048, 7) or layout(run) != layout(plan)
        or len(full) != 5 or len(forward_backward) != 5
        or not all(0 < fb <= step < math.inf for fb, step in zip(forward_backward, full, strict=True))
    ):
        raise RuntimeError(f"Unexpected training result for {label}: {run}")
    return {
        "tp_pp_dp": plan["tp_pp_dp"], "stage_layers": plan["stage_layers"],
        "warmup_steps": 2, "timed_steps": len(full), "optimizer_updates": run["optimizer_updates"],
        "step_ms": 1000 * mean(full), "forward_backward_ms": 1000 * mean(forward_backward),
        "tokens_per_second": 2048 / mean(full),
    }


previous = read("previous-summary.json")
if (previous["num_layers"], previous["sequence_length"], previous["global_batch_size"], previous["transport"]) != (
    4, 256, 8, "native_nccl"
):
    raise RuntimeError("The previous benchmark does not match the four-layer MR-V100 workload.")

tp_layout = ((2, 1, 1), (4,))
expected_layouts = {tp_layout, ((1, 2, 1), (3, 1)), ((1, 2, 1), (2, 2))}
old_scores = {layout(plan): score(plan) for plan in previous["candidate_scores"]}
updated = {layout(plan): plan for plan in read("candidates.json")}
selected = read("selection.json")["after_vocab"]
selected_key = layout(selected)
previous_audit_score = read("previous-score.json")["forward_backward_score_ms"]
if old_scores.keys() != expected_layouts or updated.keys() != expected_layouts:
    raise RuntimeError(f"Candidate layouts differ from the original run: {list(updated)}")
if not 0 < previous_audit_score < math.inf:
    raise RuntimeError(f"Invalid original TP2 audit score: {previous_audit_score}")
if (
    selected_key not in updated or not math.isclose(score(selected), score(updated[selected_key]))
    or not math.isclose(score(selected), min(map(score, updated.values())))
):
    raise RuntimeError(f"Arena selection does not match the lowest candidate score: {selected}")

counts = read("tp-counts.json")
changes = [
    {**plan, "previous_estimated_forward_backward_ms": old_scores[key],
     "estimate_change_ms": score(plan) - old_scores[key]}
    for key, plan in updated.items()
]
result = {
    "transport": "native_nccl",
    "tp_collectives": counts,
    "candidate_scores": changes,
    "previous_audited_tp2_estimate_ms": previous_audit_score,
    "tp2_estimate_change_since_audit_ms": score(updated[tp_layout]) - previous_audit_score,
    "previous_selected": previous["arena_selected"],
    "selected": selected,
    "previous_fastest_measured_layout": previous["fastest_measured_layout"],
}
write(output / "selection-comparison.json", result)
print("TEST5_MR_TP_RULES_SELECTION", json.dumps(result), flush=True)

measurements = {}
for key in dict.fromkeys((tp_layout, ((1, 2, 1), (3, 1)), selected_key)):
    plan = updated[key]
    measurements[plan["case"]] = replay(plan)

selected_case = updated[selected_key]["case"]
tp_case = updated[tp_layout]["case"]
result["measurements"] = measurements
result["selected_training_label"] = selected_case
result["selected_faster_than_tp2"] = (
    measurements[selected_case]["step_ms"] < measurements[tp_case]["step_ms"]
    if selected_key != tp_layout else None
)
write(output / "summary.json", result)
print("TEST5_MR_TP_RULES_RESULT", json.dumps(result), flush=True)
PY_COMPARE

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
  --standalone --nnodes=1 --nproc-per-node=1 "$results/verify_rule_scores.py" \
  --num-mlus 2 "${workload[@]}" --profiled-data-path "$results/mr-v100-profile.pkl"

python3 -u "$results/compare_rule_scores.py" "$results" --num-nodes 1 "${workload[@]}"
CONTAINER
