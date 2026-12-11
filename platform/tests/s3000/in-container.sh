#!/usr/bin/env bash
set -euo pipefail

run_dir=$1
venv=$2
sdk=$3
profile_dir=$4
tests="$run_dir/platform/tests/s3000"
out="$run_dir/results"
[[ -x "$venv/bin/python" && -d "$sdk/lib" ]] || {
    printf 'Missing container Python or MUSA libraries: %s/bin/python, %s/lib\n' "$venv" "$sdk" >&2
    exit 1
}
mkdir -p -- "$out"
python="$venv/bin/python"
export MUSA_HOME="$sdk"
export PATH="$venv/bin:$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/musa:$MUSA_HOME/lib"
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$tests:$run_dir/crius-torch:$run_dir/Megatron-LM"
export ARENA_S3000_PROFILE="$out/s3000-dual-profile.pkl" ARENA_TEST5_SEQ=256

if [[ -n $profile_dir ]]; then
    for name in s3000-dual-profile.pkl vocab-communication.json; do
        if [[ ! -s "$profile_dir/$name" ]]; then
            printf 'Missing same-workload S3000 input: %s/%s\n' "$profile_dir" "$name" >&2
            exit 1
        fi
        cp -- "$profile_dir/$name" "$out/"
    done
    printf 'TEST5_S3000_STAGE_PROBE_SOURCE %s\n' "$profile_dir"
fi

"$python" - <<'PY'
from importlib.metadata import version
import pybind11
import sentencepiece
import psutil
import torch
import torch_musa

count = torch.musa.device_count()
if count != 2:
    raise RuntimeError(f"Expected two visible MUSA devices, got {count}.")
print(f"TEST5_S3000_ENV torch={torch.__version__} torch_musa={version('torch-musa')} devices={count}")
PY
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
includes=$("$python" -m pybind11 --includes)
make -C "$run_dir/Megatron-LM/megatron/core/datasets" "LIBEXT=$suffix" "CPPFLAGS=$includes"

cd "$run_dir/crius-torch"
torchrun=("$python" -u -m torch.distributed.run --standalone --nnodes=1)
workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)

if [[ -z $profile_dir ]]; then
    timeout -k 15s 600s "${torchrun[@]}" --nproc-per-node=2 \
        "$tests/profile_workload.py" comm "$ARENA_S3000_PROFILE"
    LOCAL_RANK=0 WORLD_SIZE=2 LOCAL_WORLD_SIZE=2 timeout -k 15s 1800s \
        "$python" -u "$tests/profile_workload.py" compute "$ARENA_S3000_PROFILE"
    timeout -k 15s 600s "${torchrun[@]}" --nproc-per-node=2 \
        "$tests/measure_vocab_communication.py" "$out/vocab-communication.json" 256 2
fi

run_layout() {
    local phase=$1 case=$2 label=$3
    timeout -k 15s 900s "${torchrun[@]}" --nproc-per-node=2 "$tests/benchmark.py" \
        "$out/$phase-plan-$case.json" "$label" 1 "$out/$phase-$case.json" \
        "${workload[@]}" --num-iters 7
}

"$python" "$tests/stage_trial.py" prepare
printf 'TEST5_S3000_STAGE_PROBE_START case=tp2\n'
ARENA_STAGE_PROBE=1 run_layout probe tp2 baseline
printf 'TEST5_S3000_STAGE_PROBE_START case=pp2_auto\n'
ARENA_STAGE_PROBE=1 run_layout probe pp2_auto pp_auto
"$python" "$tests/stage_trial.py" prices

timeout -k 15s 900s "${torchrun[@]}" --nproc-per-node=1 "$tests/stage_trial.py" score \
    --num-gpus 2 "${workload[@]}" --profiled-data-path "$ARENA_S3000_PROFILE"

printf 'TEST5_S3000_STAGE_PROBE_REPLAY case=tp2\n'
ARENA_STAGE_PROBE=0 run_layout replay tp2 baseline
printf 'TEST5_S3000_STAGE_PROBE_REPLAY case=pp2_auto\n'
ARENA_STAGE_PROBE=0 run_layout replay pp2_auto pp_auto
"$python" "$tests/stage_trial.py" report
