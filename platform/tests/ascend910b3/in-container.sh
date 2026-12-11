#!/usr/bin/env bash
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
out=$PWD
previous=$1
tests="$out/test"
source_copy="$out/crius-torch"
py=/opt/arena-venv/bin/python

export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$tests:$source_copy:$out/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export ARENA_ASCEND_TEST5_OUTPUT="$out"
printf 'TEST5_ASCEND_STAGE_PROBE_DIR %s\n' "$out"

if [[ ! -x "$py" ]]; then
    bash "$out/support/setup-venv.sh"
else
    "$py" "$out/support/fix_torch_npu_import.py"
fi
"$py" - <<'PY'
import torch
import torch_npu

versions = (torch.__version__.split('+', 1)[0], torch_npu.__version__)
count = torch.npu.device_count()
if versions != ('2.6.0', '2.6.0') or count != 2:
    raise RuntimeError(f'Expected Torch 2.6.0 and TorchNPU 2.6.0 with two visible NPUs, found {versions}, {count} NPUs.')
print(f'TEST5_ASCEND_ENV torch={torch.__version__} torch_npu={torch_npu.__version__} npus={count}')
PY
"$py" -m pip install --disable-pip-version-check --only-binary=:all: \
    sentencepiece==0.2.1 pybind11==2.13.6 packaging psutil
build_packages=()
command -v g++ >/dev/null || build_packages+=(g++)
command -v make >/dev/null || build_packages+=(make)
if (( ${#build_packages[@]} )); then
    apt-get update -qq
    apt-get install -y --no-install-recommends "${build_packages[@]}"
fi
include=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ ! -r "$include/Python.h" ]]; then
    printf 'Missing Python development header: %s/Python.h\n' "$include" >&2
    exit 1
fi
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
includes=$("$py" -m pybind11 --includes)
make -C "$out/Megatron-LM/megatron/core/datasets" "LIBEXT=$suffix" "CPPFLAGS=$includes"

workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)
torchrun=("$py" -u -m torch.distributed.run --standalone --nnodes=1)

if [[ -z "$previous" ]]; then
    previous="$out/profile"
    mkdir -- "$previous"
    profile="$previous/profile-ascend.pkl"
    for operation in all_reduce p2p; do
        timeout -k 15s 600s "${torchrun[@]}" --nproc-per-node=2 \
            "$tests/profile_workload.py" "$operation" "$profile" 256 2>&1 | tee "$out/$operation.log"
    done
    timeout -k 15s 1200s "$py" -u "$tests/profile_workload.py" compute "$profile" 256 \
        2>&1 | tee "$out/profile.log"
    timeout -k 15s 300s "${torchrun[@]}" --nproc-per-node=2 "$tests/vocab_communication.py" \
        "$previous/vocab-communication.json" 2>&1 | tee "$out/vocab-communication.log"
fi
for filename in profile-ascend.pkl vocab-communication.json; do
    if [[ ! -s "$previous/$filename" ]]; then
        printf 'Missing Ascend Test 5 profile input: %s/%s\n' "$previous" "$filename" >&2
        exit 1
    fi
done
printf 'TEST5_ASCEND_STAGE_PROBE_SOURCE %s\n' "$previous"
mkdir -- "$out/discovery"
cp -- "$previous/vocab-communication.json" "$out/"
cp -- "$previous/vocab-communication.json" "$out/discovery/"
cp -- "$tests/stage_trial.py" "$out/stage_trial.py"

cd -- "$source_copy"

run_logged() {
    local name=$1 status
    shift
    if timeout -k 15s 900s "$@" >"$out/$name.log" 2>&1; then
        sed -n '/^TEST5_ASCEND_/p' "$out/$name.log"
    else
        status=$?
        printf 'TEST5_ASCEND_STAGE_PROBE_FAILED exit=%s log=%s\n' "$status" "$out/$name.log" >&2
        tail -n 100 "$out/$name.log" >&2
        return "$status"
    fi
}

trial="$out/stage_trial.py"
tuner_args=(--num-mlus 2 "${workload[@]}" --profiled-data-path "$previous/profile-ascend.pkl")
"$py" "$trial" prepare
run_logged discover "${torchrun[@]}" --nproc-per-node=1 "$trial" discover "${tuner_args[@]}"
case_line=$("$py" "$trial" cases)
read -r -a cases <<<"$case_line"
for case in "${cases[@]}"; do
    printf 'TEST5_ASCEND_STAGE_PROBE_START case=%s\n' "$case"
    run_logged "probe-$case" "${torchrun[@]}" --nproc-per-node=2 "$trial" probe \
        timed "$case" 1 "$out/probe-plan-$case.json" "$out/probe-unused-$case.json" --num-nodes 1 "${workload[@]}"
done
"$py" -u "$trial" prices
run_logged tuner "${torchrun[@]}" --nproc-per-node=1 "$trial" score "${tuner_args[@]}"

for case in "${cases[@]}"; do
    printf 'TEST5_ASCEND_STAGE_PROBE_REPLAY case=%s\n' "$case"
    run_logged "replay-$case" "${torchrun[@]}" --nproc-per-node=2 "$tests/replay.py" \
        timed "$case" 1 "$out/replay-plan-$case.json" "$out/replay-$case.json" --num-nodes 1 "${workload[@]}"
done
"$py" -u "$trial" report
