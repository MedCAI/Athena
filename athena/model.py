import torch
from monai.networks.nets import SwinUNETR
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return self.base(x) + ((x @ a.t()) @ b.t()) * self.scaling


class CTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SwinUNETR(
            img_size=(96, 96, 96), in_channels=1, out_channels=14,
            feature_size=48, spatial_dims=3, drop_rate=0.0, attn_drop_rate=0.0,
            dropout_path_rate=0.1, use_checkpoint=False, use_v2=True,
        )
        wrapped = 0
        for module in self.backbone.swinViT.modules():
            for name in ("qkv", "proj"):
                base = getattr(module, name, None)
                if isinstance(base, nn.Linear):
                    setattr(module, name, LoRALinear(base))
                    wrapped += 1
        if wrapped != 16:
            raise RuntimeError(f"Expected 16 Swin LoRA projections, found {wrapped}")

    def forward(self, image):
        feature = self.backbone.swinViT(image)[-1]
        return F.adaptive_avg_pool3d(feature, 1).flatten(1)


def build_head():
    return nn.Sequential(nn.Linear(768, 256), nn.ReLU(inplace=True),
                         nn.Dropout(0.25), nn.Linear(256, 1))


class Athena(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CTEncoder()
        self.head_arm0 = build_head()
        self.head_arm1 = build_head()

    def forward(self, image):
        embedding = self.encoder(image)
        return torch.cat((self.head_arm0(embedding), self.head_arm1(embedding)), dim=1).sigmoid()
