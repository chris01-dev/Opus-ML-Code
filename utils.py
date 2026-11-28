import random

import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = (logits > 0).float()
    return (preds == targets).float().mean().item()
