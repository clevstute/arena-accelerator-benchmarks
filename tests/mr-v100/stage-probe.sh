#!/usr/bin/env bash
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$test_dir/../.." && pwd -P)
source "$repo_dir/scripts/node-config.sh"
mkdir -p -- "$arena_mr_trial_dir"

if (( $# != 1 )); then
  printf 'Usage: bash %s STAGE_DIAG_DIR\n' "${0##*/}" >&2
  exit 2
fi
stage_dir=$(cd -- "$1" && pwd -P)
for input in source-directory.txt arena_mr_vocab_tune.py arena_mr_vocab_train.py previous-audit.json \
    mr-v100-profile.pkl vocab-communication.json diagnosis-{tp2,pp2_auto}.json \
    trace-pp2_auto-rank{0,1}.json; do
  if [[ ! -s "$stage_dir/$input" ]]; then
    printf 'Missing stage diagnosis input: %s\n' "$stage_dir/$input" >&2
    exit 1
  fi
done
run_dir=$(cd -- "$(<"$stage_dir/source-directory.txt")" && pwd -P)
output=$(mktemp -d "$arena_mr_trial_dir/arena-iluvatar-test5-stage-probe-selection.XXXXXX")
output=$(cd -- "$output" && pwd -P)
printf 'TEST5_MR_STAGE_PROBE_DIR %s\n' "$output"
for name in arena_mr_vocab_tune.py arena_mr_vocab_train.py previous-audit.json \
    mr-v100-profile.pkl vocab-communication.json; do
  cp -- "$stage_dir/$name" "$output/"
done
cp -- "$test_dir"/{arena_mr_stage_probe,verify_rule_scores,pp2_fix}.py "$output/"

# Apply the common Crius changes to this run's own source copy.
# The stage diagnosis and earlier runs retain their reference source.
mkdir -- "$output/source"
cp -a -- "$run_dir/crius-torch" "$run_dir/Megatron-LM" "$output/source/"
run_dir="$output/source"
(
  cd -- "$run_dir/crius-torch"
  export GIT_CEILING_DIRECTORIES="$run_dir"
  git apply --check "$repo_dir/patches/crius-test5.patch"
  git apply "$repo_dir/patches/crius-test5.patch"
)

python3 "$output/arena_mr_stage_probe.py" prepare "$stage_dir"

arena_mr_docker_options
docker run "${docker_options[@]}" \
  --mount "type=bind,source=$run_dir,target=/workspace/arena,readonly" \
  --mount "type=bind,source=$output,target=/workspace/test5-results" \
  -w /workspace/arena/crius-torch \
  "$arena_mr_image" bash -s <<'CONTAINER' 2>&1 | tee "$output/run.log"
set -euo pipefail
export LD_LIBRARY_PATH="/opt/arena-corex-driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/tmp/arena-python:/workspace/arena/crius-torch:/workspace/arena/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 ARENA_MR_VOCAB_OUTPUT=/workspace/test5-results
results=$ARENA_MR_VOCAB_OUTPUT
script="$results/arena_mr_stage_probe.py"
workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)
python3 -m pip install --disable-pip-version-check --timeout 20 --retries 1 \
  --only-binary=:all: --no-deps --target /tmp/arena-python sentencepiece==0.2.1

for case in tp2 pp2_auto; do
  printf 'TEST5_MR_STAGE_PROBE_START case=%s\n' "$case"
  timeout -k 15s 900s python3 -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=2 "$script" probe \
    timed "$case" 1 "$results/probe-plan-$case.json" "$results/probe-unused-$case.json" --num-nodes 1 "${workload[@]}"
done
python3 -u "$script" prices
timeout -k 15s 900s python3 -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=1 "$script" score \
  --num-mlus 2 "${workload[@]}" --profiled-data-path "$results/mr-v100-profile.pkl"

for case in tp2 pp2_auto; do
  printf 'TEST5_MR_STAGE_PROBE_REPLAY case=%s\n' "$case"
  timeout -k 15s 900s python3 -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=2 "$results/arena_mr_vocab_train.py" \
    timed "$case" 1 "$results/replay-plan-$case.json" "$results/replay-$case.json" --num-nodes 1 "${workload[@]}"
done
python3 -u "$script" report
CONTAINER
