#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )) || [[ ! -f "$1" ]]; then
    printf 'Usage: bash %s /absolute/path/to/torch_mlu-*.whl\n' "$0" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
work="${ARENA_MLU_WORK_DIR:-$HOME/arena-mlu580-test5}"
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3.10 -m venv "$work/.venv"
source "$work/.venv/bin/activate"
python -m pip install 'torch==2.4.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'setuptools==75.8.0' 'pybind11==2.13.6' 'numpy==1.26.4' \
    wheel psutil packaging sentencepiece "$1"
python -m pip install --no-build-isolation --no-deps "$root/Megatron-LM" "$root/crius-torch"
python - <<'PY'
import torch
import torch_mlu
import torch_mlu.utils.gpu_migration
from crius.train_backend.megatron.training import trainer

if not torch.mlu.is_available():
    raise SystemExit("No visible MLU. Check the drivers and device assignment.")
print("MLU available:", torch.mlu.get_device_name(0))
PY
