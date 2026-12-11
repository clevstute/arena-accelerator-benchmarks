# Shared environment for the two-node MLU580 launches.
arena_mlu_test="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
arena_mlu_root="$(cd -- "$arena_mlu_test/../../.." && pwd -P)"
: "${ARENA_MLU_NODE_RANK:?Set ARENA_MLU_NODE_RANK to 0 or 1 on each node.}"
: "${ARENA_MLU_MASTER_ADDR:?Set ARENA_MLU_MASTER_ADDR to the internal address of rank 0.}"
rank="$ARENA_MLU_NODE_RANK"
case "$rank" in
    0|1) ;;
    *) printf 'Invalid node rank: %s\n' "$rank" >&2; exit 2 ;;
esac

work="${ARENA_MLU_WORK_DIR:-$HOME/arena-mlu580-test5}"
py="${ARENA_MLU_PYTHON:-$work/.venv/bin/python}"
profile="${ARENA_MLU_PROFILE:-$work/profile/mlu580-dual-profile.pkl}"
[[ -x "$py" ]] || { printf 'Missing test Python: %s\n' "$py" >&2; exit 1; }

mkdir -p -- "$work"
work="$(cd -- "$work" && pwd -P)"
if [[ "$profile" != /* ]]; then
    printf 'ARENA_MLU_PROFILE must be an absolute path: %s\n' "$profile" >&2
    exit 2
fi
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n "${ARENA_MLU_NET_IFACE:-}" ]]; then
    export GLOO_SOCKET_IFNAME="$ARENA_MLU_NET_IFACE"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$arena_mlu_root/crius-torch${PYTHONPATH:+:$PYTHONPATH}"
launcher=("$py" -u -m torch.distributed.run --nproc-per-node=1 --max-restarts=0)
cd -- "$arena_mlu_root/crius-torch"
