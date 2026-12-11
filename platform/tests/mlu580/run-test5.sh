#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help ]] || (( $# )); then
    printf '%s\n' 'Load the node configuration, then run this script on both MLU580 nodes.'
    exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if [[ "$rank" == 0 && ! -s "$profile" ]]; then
    printf 'Missing MLU580 profile: %s\n' "$profile" >&2
    exit 1
fi

out="$(mktemp -d "$work/stage-probe.XXXXXX")"
exec > >(tee "$out/run.log") 2>&1
printf 'TEST5_MLU_STAGE_PROBE_DIR rank=%s %s\n' "$rank" "$out"
trial_script="$out/stage_trial.py"
cp -- "$arena_mlu_test/stage_trial.py" "$trial_script"
if [[ "$rank" == 0 ]]; then
    cp -- "$profile" "$out/mlu580-dual-profile.pkl"
fi

run_logged() {
    local name=$1 status
    shift
    printf 'TEST5_MLU_STAGE_PROBE_STAGE rank=%s %s\n' "$rank" "$name"
    "$@" > "$out/$name.log" 2>&1 || {
        status=$?
        tail -n 100 "$out/$name.log" >&2
        return "$status"
    }
    grep '^TEST5_MLU_STAGE_PROBE_' "$out/$name.log"
}

workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)
port="${ARENA_MLU_STAGE_PROBE_PORT:-29664}"
if [[ ! "$port" =~ ^[0-9]{4,5}$ ]] || (( 10#$port < 1024 || 10#$port > 65532 )); then
    printf 'Invalid base TCP port: %s\n' "$port" >&2
    exit 2
fi
port=$((10#$port))

run_distributed() {
    local mode=$1 layout=$2
    run_logged "$mode-$layout" timeout -k 15s 1200s "${launcher[@]}" \
        --nnodes=2 --node-rank="$rank" --master-addr="$ARENA_MLU_MASTER_ADDR" --master-port="$port" \
        --rdzv-conf=timeout=600 "$trial_script" "$mode" "$layout" "${workload[@]}"
    port=$((port + 1))
}

run_distributed probe tp2
run_distributed probe pp2_auto
if [[ "$rank" == 0 ]]; then
    run_logged tuner timeout -k 15s 540s "${launcher[@]}" --standalone \
        "$trial_script" score --num-nodes 2 --num-mlus 1 "${workload[@]}" \
        --profiled-data-path "$out/mlu580-dual-profile.pkl"
    [[ -s "$out/stage-probe-selection.json" ]]
fi
run_distributed replay tp2
run_distributed replay pp2_auto
if [[ "$rank" == 0 ]]; then
    "$py" -u "$trial_script" report
fi
