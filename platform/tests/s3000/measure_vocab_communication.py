import json
import math
import sys
from datetime import timedelta
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from arena_s3000_device import DEVICE, RANK, accelerator
from run_arena_s3000 import configure_host_staged_collectives


@record
def main():
    output = Path(sys.argv[1])
    seq_length, micro_batch_size = map(int, sys.argv[2:])
    shape = (seq_length, micro_batch_size)
    operations = (dist.ReduceOp.MAX, dist.ReduceOp.SUM, dist.ReduceOp.SUM)
    expected_values = (2, 3, 3)
    warmup, samples = 10, 50
    accelerator.set_device(DEVICE)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    try:
        tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
        staged = configure_host_staged_collectives()
        buffers = [torch.empty(shape, dtype=torch.float32, device=DEVICE) for _ in operations]
        times_ms = []
        for index in range(warmup + samples):
            for tensor in buffers:
                tensor.fill_(RANK + 1)
            accelerator.synchronize()
            dist.barrier(group=tp_group)
            start = perf_counter()
            for tensor, operation in zip(buffers, operations):
                dist.all_reduce(tensor, op=operation, group=tp_group)
            accelerator.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000
            if index >= warmup:
                times_ms.append(elapsed_ms)

        if staged["all_reduce"] != len(operations) * (warmup + samples):
            raise RuntimeError(f"Unexpected device all-reduce count: {staged}")
        if not all(torch.all(tensor == value).item() for tensor, value in zip(buffers, expected_values)):
            raise RuntimeError(f"Vocabulary all-reduce check failed on rank {RANK}")
        slower_rank = torch.tensor(times_ms, dtype=torch.float64, device="cpu")
        dist.all_reduce(slower_rank, op=dist.ReduceOp.MAX)
        times_ms = slower_rank.tolist()
        if not all(0 < value < math.inf for value in times_ms):
            raise RuntimeError("Invalid vocabulary communication timings")
        if RANK == 0:
            report = {
                "tp_degree": 2,
                "sequence_length": seq_length,
                "micro_batch_size": micro_batch_size,
                "tensor_shape": list(shape),
                "dtype": "float32",
                "reductions": ["max", "sum", "sum"],
                "transport": "gloo_cpu_staged",
                "warmup_samples": warmup,
                "timed_samples": samples,
                "per_microbatch_ms": mean(times_ms),
            }
            output.write_text(json.dumps(report, indent=2) + "\n")
            print("TEST5_S3000_4L_VOCAB_COMM", json.dumps(report), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
