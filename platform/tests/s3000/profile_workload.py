import math
import sys
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from arena_s3000_device import DEVICE, RANK, accelerator
from crius.offline import CriusOfflineDataManager, OfflineDataRecorder, OfflineProfileConfigs
from crius.offline import offline_profiler
from run_arena_s3000 import configure_host_staged_collectives

WARMUP, SAMPLES = 3, 7
MICRO_BATCH, SEQUENCE, HIDDEN, VOCAB = 2, 256, 4096, 50_000
ACTIVATION = MICRO_BATCH * SEQUENCE * HIDDEN
ALL_REDUCE_SIZES = (2, 512, 65_536, ACTIVATION, 2**24, 2**26, HIDDEN * VOCAB)
OPERATORS = ("gemm", "bmm", "baddbmm", "layernorm", "dropout", "masked_fill_", "softmax")


def measure_communication(operation):
    with torch.no_grad():
        for _ in range(WARMUP):
            operation()
        accelerator.synchronize()
        dist.barrier()
        start = perf_counter()
        for _ in range(SAMPLES):
            operation()
        accelerator.synchronize()
        elapsed = torch.tensor((perf_counter() - start) * 1000 / SAMPLES, dtype=torch.float64, device="cpu")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    latency = elapsed.item()
    if not 0 < latency < math.inf:
        raise ValueError(f"Invalid communication latency: {latency}")
    return latency


def profile_communication(path):
    recorder = OfflineDataRecorder(str(path.parent), path.name)
    staged = configure_host_staged_collectives()
    count = WARMUP + SAMPLES
    for size in ALL_REDUCE_SIZES:
        tensor = torch.full((size,), RANK + 1, dtype=torch.float16, device=DEVICE)
        latency = measure_communication(lambda: dist.all_reduce(tensor))
        expected = 3 * 2 ** (count - 1)
        if not torch.all(tensor == expected).item():
            raise RuntimeError(f"FP16 staged all-reduce produced incorrect values at {size} elements.")
        if RANK == 0:
            recorder.write_one_entry(f"all_reduce__n1__gs2__d{size}", latency, None)
            print(f"TEST5_S3000_COMM all_reduce elements={size} latency_ms={latency:.6f}", flush=True)

    if DEVICE.type == "musa" and staged["all_reduce"] != count * len(ALL_REDUCE_SIZES):
        raise RuntimeError(f"Unexpected number of MUSA staged reductions: {staged}")

    send = torch.full((ACTIVATION,), RANK + 1, dtype=torch.float16, device=DEVICE)
    received = torch.empty_like(send)
    peer = 1 - RANK

    def exchange(direction):
        ops = []
        host_in = None
        if direction == "both" or direction == RANK:
            host_out = send.to("cpu", copy=True).contiguous()
            ops.append(dist.P2POp(dist.isend, host_out, peer))
        if direction == "both" or direction == peer:
            host_in = torch.empty_like(received, device="cpu")
            ops.append(dist.P2POp(dist.irecv, host_in, peer))
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        if host_in is not None:
            received.copy_(host_in)

    latencies = []
    for direction in (0, 1, "both"):
        latencies.append(measure_communication(lambda: exchange(direction)))
        if direction != RANK and not torch.all(received == peer + 1).item():
            raise RuntimeError(f"Incorrect staged P2P values on rank {RANK}, direction={direction}.")
    if RANK == 0:
        recorder.write_one_entry(f"p2p__n1__gs2__d{ACTIVATION}", latencies, None)
        recorder.store()
        print(f"TEST5_S3000_COMM p2p elements={ACTIVATION} latency_ms={latencies}", flush=True)


class ProfilerTorch:
    cuda = accelerator

    def __getattr__(self, name):
        return getattr(torch, name)


def profile_compute(path):
    heads = [16, 32]
    hidden_dims = [2048, HIDDEN, 8192, 16384]
    config = OfflineProfileConfigs(
        device=str(DEVICE),
        dtype=torch.float16,
        min_batch_size=MICRO_BATCH,
        max_batch_size=MICRO_BATCH,
        min_seq_len=SEQUENCE,
        max_seq_len=SEQUENCE,
        num_warmup_steps=WARMUP,
        num_profile_steps=SAMPLES,
        use_torch_empty_to_init_weight=False,
        gemm_left_op_hidden_dims=hidden_dims,
        gemm_right_op_hidden_dims=[2048, HIDDEN, 6144, 8192, 12288, 16384, VOCAB // 2, VOCAB],
        bmm_op_hidden_dims=[2048, HIDDEN],
        baddbmm_op_hidden_dims=[2048, HIDDEN],
        num_attn_heads_per_rank=heads,
        layernorm_op_hidden_dims=hidden_dims,
        dropout_op_hidden_dims=hidden_dims,
        dropout_op_num_attn_heads=heads,
        masked_fill_op_num_attn_heads=heads,
        softmax_op_num_attn_heads=heads,
    )
    profiler = CriusOfflineDataManager(config, str(path.parent), path.name)
    records = profiler.recorder.data
    if not all(f"all_reduce__n1__gs2__d{n}" in records for n in ALL_REDUCE_SIZES):
        raise RuntimeError("Incomplete S3000 all-reduce profile.")
    if f"p2p__n1__gs2__d{ACTIVATION}" not in records:
        raise RuntimeError("Missing S3000 P2P profile.")

    # Only the offline profiler's CUDA event and cache calls are redirected.
    with patch.object(offline_profiler, "torch", ProfilerTorch()):
        for operator in OPERATORS:
            profiler.profile(operator)
            measurements = [
                entry["latency_ms"] for key, entry in records.items()
                if key.startswith(operator + "__")
            ]
            if not measurements or not all(0 < ms < math.inf for ms in measurements):
                raise RuntimeError(f"Missing or invalid {operator} timings.")
            print(f"TEST5_S3000_OP {operator} measurements={len(measurements)}", flush=True)
    print(f"TEST5_S3000_PROFILE_READY entries={len(records)} path={path}", flush=True)


@record
def main():
    action, filename = sys.argv[1:]
    path = Path(filename)
    accelerator.set_device(DEVICE)
    torch.manual_seed(1234)
    if action == "compute":
        profile_compute(path)
    elif action == "comm":
        dist.init_process_group("gloo", timeout=timedelta(minutes=3))
        try:
            profile_communication(path)
        finally:
            dist.destroy_process_group()
    else:
        raise ValueError(f"Unknown profiling action: {action}")


if __name__ == "__main__":
    main()
