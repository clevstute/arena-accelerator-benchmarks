import math
import sys
from pathlib import Path

import torch
import torch_mlu
import torch_mlu.utils.gpu_migration
from crius.offline.offline_profiler import CriusOfflineDataManager, OfflineProfileConfigs
from torch.distributed.elastic.multiprocessing.errors import record

MICRO_BATCH = 2
SEQUENCE = 256
HIDDEN = 4096
ACTIVATION_ELEMENTS = MICRO_BATCH * SEQUENCE * HIDDEN
ALL_REDUCE_ELEMENTS = (2, 512, 65_536, ACTIVATION_ELEMENTS, 2**24, 2**26, HIDDEN * 50_000)


@record
def main():
    action, path = sys.argv[1:]
    profile = Path(path)
    torch.mlu.set_device(0)
    heads = [16, 32]
    hidden_dims = [2048, HIDDEN, 8192, 16384]
    configs = OfflineProfileConfigs(
        device="mlu:0",
        dtype=torch.float16,
        min_batch_size=MICRO_BATCH,
        max_batch_size=MICRO_BATCH,
        min_seq_len=SEQUENCE,
        max_seq_len=SEQUENCE,
        num_warmup_steps=3,
        num_profile_steps=7,
        force_overwrite=(action != "compute"),
        use_torch_empty_to_init_weight=False,
        use_many_to_many_p2p_offline_data=True,
        many_to_many_p2p_rank_mapping={0: 1, 1: 0},
        many_to_many_sender_ranks=[0],
        many_to_many_recver_ranks=[1],
        comm_data_sizes=list(ALL_REDUCE_ELEMENTS if action == "all_reduce" else [ACTIVATION_ELEMENTS]),
        gemm_left_op_hidden_dims=hidden_dims,
        gemm_right_op_hidden_dims=[2048, HIDDEN, 6144, 8192, 12288, 16384, 25000, 50000],
        bmm_op_hidden_dims=[2048, HIDDEN],
        baddbmm_op_hidden_dims=[2048, HIDDEN],
        num_attn_heads_per_rank=heads,
        layernorm_op_hidden_dims=hidden_dims,
        dropout_op_hidden_dims=hidden_dims,
        dropout_op_num_attn_heads=heads,
        masked_fill_op_num_attn_heads=heads,
        softmax_op_num_attn_heads=heads,
    )
    profiler = CriusOfflineDataManager(configs, str(profile.parent), profile.name)
    if action in ("all_reduce", "p2p"):
        profiler.profile(action)
        return

    records = profiler.recorder.data
    required = [f"all_reduce__n2__gs2__d{n}" for n in ALL_REDUCE_ELEMENTS]
    for key in required:
        latency = records.get(key, {}).get("latency_ms")
        if not isinstance(latency, (float, int)) or not 0 < latency < math.inf:
            raise SystemExit(f"Missing or invalid cross-node profile for {key}. Run comm on both nodes.")
    p2p_key = f"p2p__n2__gs2__d{ACTIVATION_ELEMENTS}"
    latency = records.get(p2p_key, {}).get("latency_ms")
    if not isinstance(latency, list) or len(latency) != 3 or any(
        not 0 < value < math.inf for value in latency
    ):
        raise SystemExit(f"Missing or invalid cross-node profile for {p2p_key}. Run comm on both nodes.")

    for opcode in ("gemm", "bmm", "baddbmm", "layernorm", "dropout", "masked_fill_", "softmax"):
        profiler.profile(opcode)


if __name__ == "__main__":
    main()
