import torch
import torch.nn.functional as F

from megatron.core import parallel_state, tensor_parallel
from megatron.core.models.common.language_module.language_module import LanguageModule
from crius.train_backend.megatron.layers import ColumnParallelLinear, RowParallelLinear


def validate_training_model(model):
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    if tp_size != 2:
        raise RuntimeError(f"Expected the paired TP=2 replay, got TP={tp_size}.")
    if type(model).compute_language_model_loss is not LanguageModule.compute_language_model_loss:
        raise RuntimeError("GPT is not using the Megatron language-model loss.")

    def mark(parameter, dimension):
        expected = (True, dimension, 1)
        if hasattr(parameter, "tensor_model_parallel"):
            found = (
                parameter.tensor_model_parallel,
                parameter.partition_dim,
                parameter.partition_stride,
            )
            if found != expected:
                raise RuntimeError(f"Wrong TP weight metadata {found}, expected {expected}.")
        else:
            tensor_parallel.set_tensor_model_parallel_attributes(parameter, *expected)

    for layer in model.modules():
        if isinstance(layer, ColumnParallelLinear):
            mark(layer.weight, 0)
            if layer.bias is not None:
                mark(layer.bias, 0)
        elif isinstance(layer, RowParallelLinear):
            mark(layer.weight, 1)

    device = model.output_layer.weight.device
    rank = parallel_state.get_tensor_model_parallel_rank()
    if model.output_layer.weight.shape[0] * tp_size != model.vocab_size:
        raise RuntimeError("Invalid output vocabulary partition.")
    logits = torch.tensor([
        [[-0.5, 0.75, 1.5, 0.125, -1.5, 0.25, 0.625, 0.375]],
        [[1.25, -0.125, -1.5, 1.125, -0.5, 0.75, -0.25, 1.625]],
        [[0.25, 0.5, -0.75, -1.0, 1.125, 1.25, -1.625, -0.875]],
        [[-0.875, 1.125, 0.625, 0.875, 1.5, -1.625, 0.125, -1.5]],
    ], dtype=torch.float32, device="cpu").requires_grad_()
    labels = torch.tensor([[1, 7, 4, 3]], device="cpu")
    shard = slice(rank * 4, (rank + 1) * 4)
    local_logits = logits.detach()[..., shard].contiguous().to(
        device=device, dtype=torch.float16
    ).requires_grad_()

    expected_loss = F.cross_entropy(logits.permute(1, 2, 0), labels, reduction="none")
    expected_loss.sum().backward()
    actual_loss = model.compute_language_model_loss(labels.to(device), local_logits)
    actual_loss.sum().backward()
    torch.testing.assert_close(
        actual_loss.detach().cpu(), expected_loss.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        local_logits.grad.cpu(), logits.grad[..., shard].to(torch.float16),
        rtol=2e-3, atol=1e-5,
    )
    print(f"TEST5_ASCEND_VOCAB_PASS tp_rank={rank} device={device} loss_and_gradient=ok", flush=True)
