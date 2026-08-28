import torch
import numpy as np
import random


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def to_float(x):
    return float(x.detach().cpu().item() if torch.is_tensor(x) else x)

