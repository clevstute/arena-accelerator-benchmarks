#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  printf '用法 bash %s EMPTY_WORK_DIR\n' "$0" >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$script_dir/../.." && pwd -P)
source "$script_dir/node-config.sh"
mkdir -p -- "$1"
run_dir=$(cd -- "$1" && pwd -P)
if [[ -n $(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  printf '源码准备需要空目录 %s\n' "$run_dir" >&2
  exit 1
fi

cp -a -- "$repo_dir/crius-torch" "$repo_dir/Megatron-LM" "$run_dir/"
cp -- "$script_dir/arena_mr_vocab_check.py" "$run_dir/crius-torch/"

arena_mr_docker_options
docker run "${docker_options[@]}" \
  --mount "type=bind,source=$run_dir,target=/workspace/arena" \
  -w /workspace/arena/crius-torch \
  "$arena_mr_image" bash -s <<'CONTAINER'
set -euo pipefail
export LD_LIBRARY_PATH="/opt/arena-corex-driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/tmp/arena-python:/workspace/arena/crius-torch:/workspace/arena/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

python3 -m pip install --disable-pip-version-check --timeout 20 --retries 1 \
  --only-binary=:all: --no-deps --target /tmp/arena-python sentencepiece==0.2.1 pybind11==2.13.6

dataset_dir=/workspace/arena/Megatron-LM/megatron/core/datasets
python_include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
build_packages=()
command -v make >/dev/null || build_packages+=(make)
command -v g++ >/dev/null || build_packages+=(g++)
[[ -r "$python_include/Python.h" ]] || build_packages+=(python3.12-dev)
if ((${#build_packages[@]})); then
  apt-get update -qq
  apt-get install -y --no-install-recommends "${build_packages[@]}"
fi

helper_includes=$(python3 -m pybind11 --includes)
if [[ ! -r "$python_include/Python.h" ]]; then
  helper_includes+=" -I/usr/include/python3.12"
fi
helper_suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
make -C "$dataset_dir" "LIBEXT=$helper_suffix" "CPPFLAGS=$helper_includes"
python3 -u -c 'from megatron.core.datasets import helpers; print(f"DATASET_HELPERS_READY {helpers.__file__}")'
CONTAINER
