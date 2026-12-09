#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Author: Chunyu Xue

""" Shadow model loader. """

from typing import (Optional, Callable, Dict, Any)

import torch
from torch import nn
from torch._subclasses import FakeTensorMode

from crius.loader.model.loader import BaseModelLoader
from crius.global_envs import global_configs

__all__ = [
    "ShadowModelLoader",
]


class ShadowModelLoader(BaseModelLoader):
    """ Shadow model loader to instantiate with fake tensors. """

    def __init__(
        self, model_provider: Optional[Callable], 
        model_kwargs: Dict[str, Any] = {},
        fake_device_str: str = "cpu",   # Only simulation
    ) -> None:
        super().__init__(model_provider, model_kwargs, fake_device_str)

        # Shift .device attr of fake model parameters
        torch.__future__.set_swap_module_params_on_conversion(True)
        
    def load(self) -> Optional[nn.Module]:
        """ Load model with fake tensors. """
        
        with FakeTensorMode(allow_non_fake_inputs=True) as global_fake_mode:
            model = self.model_provider(**self.model_kwargs) if self.model_provider else None
            assert isinstance(model, nn.Module) or model is None
            if model:
                _arena_move_shadow_model(model, self.device_str)
            
            # Fake tensor check
            for param in model.parameters():
                assert isinstance(param, torch._subclasses.FakeTensor), \
                    f"Parameter {param.__class__} is not a FakeTensor."
                
            if global_configs.training_backend == "megatron":
                from megatron.core.utils import get_model_config
                from megatron.core.distributed import DistributedDataParallelConfig
                from megatron.core.distributed import DistributedDataParallel as DDP
            
                # Wrap with torch ddp module
                config=get_model_config(model)
                ddp_config = DistributedDataParallelConfig()
                model = DDP(
                    config=config,
                    ddp_config=ddp_config,
                    module=model,
                )

            return model


def _arena_move_shadow_model(model, device):
    import torch

    # Stage the conversions before rebinding so tied parameters stay tied.
    slots = [
        (registry, name, tensor)
        for module in model.modules()
        for registry in (module._parameters, module._buffers)
        for name, tensor in registry.items()
        if tensor is not None
    ]
    replacements = {}
    with torch.no_grad():
        for _, _, tensor in slots:
            key = id(tensor)
            if key in replacements:
                continue
            moved = tensor.to(device=device)
            if moved is not tensor and isinstance(tensor, torch.nn.Parameter):
                moved = torch.nn.Parameter(moved, requires_grad=tensor.requires_grad)
                if tensor.grad is not None:
                    moved.grad = tensor.grad.to(device=device)
                for name, value in vars(tensor).items():
                    vars(moved).setdefault(name, value)
            replacements[key] = moved
    for registry, name, tensor in slots:
        registry[name] = replacements[id(tensor)]
    print(f"ARENA_SHADOW_MOVE device={device} unique_tensors={len(replacements)}", flush=True)
    return model
