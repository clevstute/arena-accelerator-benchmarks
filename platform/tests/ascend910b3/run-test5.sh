#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash %s [--profile-dir /absolute/container/profile-directory]\n' "$0"
}

profile_dir=
case $# in
    0) ;;
    1) if [[ $1 == --help || $1 == -h ]]; then usage; exit 0; fi; usage >&2; exit 2 ;;
    2) if [[ $1 != --profile-dir || $2 != /* ]]; then usage >&2; exit 2; fi; profile_dir=$2 ;;
    *) usage >&2; exit 2 ;;
esac

tests=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$tests/../../.." && pwd -P)
scripts="$repo/platform/scripts"
container=${ARENA_ASCEND_CONTAINER:-arena-ascend910b3-test5}
workload=${ARENA_ASCEND_WORKLOAD_DIR:-/root/arena-ascend-test5-delivery}
for path in "$repo/crius-torch/scripts/bench_parallel_tuner.py" "$repo/Megatron-LM/megatron/core/__init__.py"; do
    if [[ ! -s "$path" ]]; then
        printf 'Missing Test 5 source: %s\n' "$path" >&2
        exit 1
    fi
done

if docker container inspect "$container" >/dev/null 2>&1; then
    docker start "$container" >/dev/null
else
    bash "$scripts/create-container.sh" >/dev/null
fi

run=$(docker exec "$container" bash -e -c '
    mkdir -p -- "$1"
    mktemp -d "$1/test5.XXXXXX"
' _ "$workload")
docker exec "$container" mkdir -- "$run/test" "$run/support"
docker cp "$repo/crius-torch" "$container:$run/crius-torch"
docker cp "$repo/Megatron-LM" "$container:$run/Megatron-LM"
docker cp "$tests/." "$container:$run/test/"
docker cp "$scripts/." "$container:$run/support/"

log=$(mktemp "${TMPDIR:-/tmp}/arena-ascend-test5.XXXXXX.log")
printf 'TEST5_ASCEND_STAGE_PROBE_LOG %s\n' "$log"
docker exec -i -w "$run" "$container" bash test/in-container.sh "$profile_dir" 2>&1 | tee "$log"
