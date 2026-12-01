from __future__ import annotations

import torch
import torch.nn as nn

from ssl_pcr.models.encoder import VocoSwinEncoder


def _mlp(in_dim: int, hidden_dim: int, depth: int, out_dim: int, dropout: float) -> nn.Sequential:
    if depth < 1:
        raise ValueError("depth must be >= 1")
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class SemiMultiLabelModel(nn.Module):
    def __init__(
        self,
        num_labels: int,
        finetune_mode: str = "lora",
        pretrained_path: str | None = None,
        img_size: tuple[int, int, int] = (96, 96, 96),
        hidden_dim: int = 256,
        head_depth: int = 2,
        dropout: float = 0.25,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.num_labels = int(num_labels)
        self.encoder = VocoSwinEncoder(
            finetune_mode=finetune_mode,
            pretrained_path=pretrained_path,
            img_size=img_size,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            use_checkpoint=use_checkpoint,
        )
        d = self.encoder.embed_dim
        self.head_arm0 = _mlp(d, hidden_dim, head_depth, self.num_labels, dropout)
        self.head_arm1 = _mlp(d, hidden_dim, head_depth, self.num_labels, dropout)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder.extract_embedding(image)
        logit0 = self.head_arm0(z)
        logit1 = self.head_arm1(z)
        return {
            "logit0": logit0,
            "logit1": logit1,
            "prob0": torch.sigmoid(logit0),
            "prob1": torch.sigmoid(logit1),
            "z": z,
        }

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
