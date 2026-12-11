import os

import torch
import torch_musa as accelerator

RANK = int(os.environ["LOCAL_RANK"])
if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 2:
    raise RuntimeError("This benchmark requires two ranks on the same host.")

DEVICE = torch.device("musa", RANK)
