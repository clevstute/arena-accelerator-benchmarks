#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help ]] || (( $# )); then
    printf '%s\n' 'Load the node configuration, then run this script on both MLU580 nodes.'
    exit 0
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
out="$(mktemp -d "$work/profile-build.XXXXXX")"
sample="$out/mlu580-dual-profile.pkl"
printf 'TEST5_MLU_PROFILE_DIR rank=%s %s\n' "$rank" "$out"

port="${ARENA_MLU_PROFILE_PORT:-29644}"
if [[ ! "$port" =~ ^[0-9]{4,5}$ ]] || (( 10#$port < 1024 || 10#$port > 65534 )); then
    printf 'Invalid profile base port: %s\n' "$port" >&2
    exit 2
fi
port=$((10#$port))
for op in all_reduce p2p; do
    timeout -k 15s 900s "${launcher[@]}" --nnodes=2 --node-rank="$rank" \
        --master-addr="$ARENA_MLU_MASTER_ADDR" --master-port="$port" --rdzv-conf=timeout=600 \
        "$arena_mlu_test/collect_profile.py" "$op" "$sample" 2>&1 | tee "$out/$op.log"
    port=$((port + 1))
done
if [[ "$rank" == 0 ]]; then
    "$py" -u "$arena_mlu_test/collect_profile.py" compute "$sample" 2>&1 | tee "$out/compute.log"
    mkdir -p -- "$(dirname -- "$profile")"
    if ! ln -- "$sample" "$profile" 2>/dev/null; then
        printf 'Profile ready at %s\nSet ARENA_MLU_PROFILE to this file to select it.\n' "$sample"
    else
        printf 'Profile ready at %s\n' "$profile"
    fi
fi
