#!/usr/bin/env bash
set -euo pipefail

profile_dir=
if (( $# )); then
    if [[ $# != 2 || $1 != --profile-dir || $2 != /* ]]; then
        printf 'Usage: bash %s [--profile-dir /absolute/path/in/container]\n' "$0" >&2
        exit 2
    fi
    profile_dir=$2
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
container=${ARENA_S3000_CONTAINER:-arena-s3000-torch}
build_root=${ARENA_S3000_BUILD_ROOT:-/opt/arena-s3000-build/source-2.5.0}
workloads=${ARENA_S3000_WORKLOADS:-/opt/arena-s3000-build/workloads}
venv=${ARENA_S3000_VENV:-$build_root/venv}
sdk=${ARENA_S3000_SDK:-$build_root/sdk}
log=$(mktemp -t arena-s3000-test5-XXXXXX.log)
printf 'TEST5_S3000_STAGE_PROBE_LOG %s\n' "$log"

docker start "$container" >/dev/null
run_dir=$(docker exec "$container" bash -c 'mkdir -p -- "$1" && mktemp -d "$1/arena-s3000-test5.XXXXXX"' bash "$workloads")
printf 'TEST5_S3000_STAGE_PROBE_DIR %s/results\n' "$run_dir"

tar -C "$repo" -cf - crius-torch Megatron-LM platform/tests/s3000 |
    docker exec -i "$container" tar -xf - -C "$run_dir"
docker exec -i "$container" bash "$run_dir/platform/tests/s3000/in-container.sh" \
    "$run_dir" "$venv" "$sdk" "$profile_dir" 2>&1 | tee "$log"
