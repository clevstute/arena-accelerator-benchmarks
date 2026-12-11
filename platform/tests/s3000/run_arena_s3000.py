import math
import runpy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from arena_s3000_device import DEVICE, RANK, accelerator


def configure_host_staged_collectives():
    """Use synchronous Gloo operations for this eager two-rank GPT benchmark."""
    all_reduce = dist.all_reduce
    broadcast = dist.broadcast
    staged = {"all_reduce": 0, "broadcast": 0}

    def host_buffer(tensor):
        host = tensor.detach().to("cpu", copy=True).contiguous()
        return host

    def staged_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if tensor.device != DEVICE:
            return all_reduce(tensor, op=op, group=group, async_op=async_op)
        if async_op:
            raise RuntimeError("Asynchronous device reductions are unsupported by this benchmark.")
        if dist.get_world_size(group) == 1:
            return
        host = host_buffer(tensor)
        if host.dtype in (torch.float16, torch.bfloat16):
            host = host.float()
        all_reduce(host, op=op, group=group)
        with torch.no_grad():
            tensor.copy_(host.to(dtype=tensor.dtype))
        staged["all_reduce"] += 1

    def staged_broadcast(tensor, src, group=None, async_op=False):
        if tensor.device != DEVICE:
            return broadcast(tensor, src=src, group=group, async_op=async_op)
        if async_op:
            raise RuntimeError("Asynchronous device broadcasts are unsupported by this benchmark.")
        if dist.get_world_size(group) == 1 and src == dist.get_rank():
            return
        is_sender = dist.get_rank() == src
        wire_dtype = torch.uint8 if tensor.dtype == torch.bool else tensor.dtype
        if is_sender:
            host = host_buffer(tensor).to(dtype=wire_dtype)
        else:
            host = torch.empty(tensor.shape, dtype=wire_dtype, device="cpu")
        broadcast(host, src=src, group=group)
        if not is_sender:
            with torch.no_grad():
                tensor.copy_(host.to(dtype=tensor.dtype))
        staged["broadcast"] += 1

    dist.all_reduce = staged_reduce
    dist.broadcast = staged_broadcast
    return staged


@record
def main():
    if accelerator.device_count() != 2:
        raise RuntimeError(f"Cannot open requested accelerator device {DEVICE}.")
    accelerator.set_device(DEVICE)
    torch.manual_seed(1234)
    staged = configure_host_staged_collectives()

    from crius.train_backend.megatron.training import trainer, utils
    from megatron.core import optimizer as optimizer_module
    from megatron.core import parallel_state

    class SmokeAdamW(torch.optim.AdamW):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, foreach=False, fused=False)

    optimizer_module.Adam = SmokeAdamW
    create_optimizer = utils.get_optimizer_and_scheduler

    def fixed_scale_optimizer(*args, **kwargs):
        kwargs["loss_scale"] = 1.0
        return create_optimizer(*args, **kwargs)

    class CheckedTrainer(trainer.Trainer):
        def train_step(self):
            config = self.megatron_config
            weight = next(
                p for name, p in self.model[0].named_parameters()
                if name.endswith("linear_fc1.weight")
            )
            if weight.device != DEVICE or weight.dtype != torch.float16:
                raise RuntimeError(f"Expected FP16 GPT weights on {DEVICE}, got {weight.device} {weight.dtype}")

            expected_shape = (2 * config.hidden_size, config.hidden_size)
            if tuple(weight.shape) != expected_shape or not weight.tensor_model_parallel:
                raise RuntimeError(f"Expected a TP=2 weight shard of shape {expected_shape}.")

            before = weight.detach().clone()
            before_samples = self.opt_param_scheduler.num_steps
            result = super().train_step()
            (micro_losses,) = result
            losses = [item["lm loss"].detach().item() for item in micro_losses]
            if len(losses) != config.num_micro_batches or not all(map(math.isfinite, losses)):
                raise RuntimeError(f"Incomplete or non-finite microbatch losses {losses}")
            if self.opt_param_scheduler.num_steps - before_samples != config.global_batch_size:
                raise RuntimeError("Megatron skipped the optimizer update.")
            if torch.equal(weight.detach().cpu(), before.cpu()):
                raise RuntimeError("The GPT projection weight did not change.")
            loss_tensor = torch.tensor(losses, dtype=torch.float32, device="cpu")
            rank_losses = [torch.empty_like(loss_tensor) for _ in range(2)]
            dist.all_gather(rank_losses, loss_tensor)
            torch.testing.assert_close(rank_losses[0], rank_losses[1], rtol=0, atol=1e-3)
            self.valid_steps += 1
            print(
                f"ARENA_GPT_TP2_STEP rank={RANK} device={DEVICE} step={self.valid_steps} "
                f"losses={losses} weight_updated=True",
                flush=True,
            )
            return result

        def train(self, *args, **kwargs):
            if (
                parallel_state.get_tensor_model_parallel_world_size() != 2
                or parallel_state.get_pipeline_model_parallel_world_size() != 1
                or parallel_state.get_data_parallel_world_size() != 1
            ):
                raise RuntimeError("The benchmark requires TP=2, PP=1, DP=1.")
            self.valid_steps = 0
            result = super().train(*args, **kwargs)
            if self.valid_steps != self.megatron_config.num_iters:
                raise RuntimeError(f"Expected {self.megatron_config.num_iters} updates, got {self.valid_steps}.")
            if not all(staged.values()):
                raise RuntimeError(f"Expected both staged collectives, got {staged}.")
            dist.barrier()
            print(
                f"ARENA_GPT_TP2_PASS rank={RANK} device={DEVICE} optimizer_updates={self.valid_steps} "
                f"staged_all_reduce={staged['all_reduce']} staged_broadcast={staged['broadcast']}",
                flush=True,
            )
            return result

    trainer.Trainer = CheckedTrainer
    utils.get_optimizer_and_scheduler = fixed_scale_optimizer
    entry = Path(__file__).resolve().parent / "crius-torch/scripts/bench_megatron.py"
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
