from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.rank = int(rank)
        self.scaling = float(alpha) / self.rank
        in_f = base.in_features
        out_f = base.out_features

        self.lora_A = nn.Parameter(torch.empty(self.rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        delta = self.dropout(x) @ a.t() @ b.t()
        return y + delta * self.scaling


def apply_lora_to_swin(
    swin_vit: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> int:
    n = 0
    for module in swin_vit.modules():
        for attr in ("qkv", "proj"):
            linear = getattr(module, attr, None)
            if isinstance(linear, nn.Linear) and not isinstance(linear, LoRALinear):
                setattr(module, attr, LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout))
                n += 1
    return n


def count_lora_params(model: nn.Module) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            total += module.lora_A.numel() + module.lora_B.numel()
    return total
