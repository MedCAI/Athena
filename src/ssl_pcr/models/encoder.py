from __future__ import annotations

import inspect
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR

from ssl_pcr.models.lora import apply_lora_to_swin, count_lora_params

FINETUNE_MODES = ("probe", "lora", "full")


class VocoSwinEncoder(nn.Module):
    embed_dim: int = 768

    def __init__(
        self,
        finetune_mode: str = "lora",
        pretrained_path: str | Path | None = None,
        img_size: tuple[int, int, int] = (96, 96, 96),
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        if finetune_mode not in FINETUNE_MODES:
            raise ValueError(f"finetune_mode must be one of {FINETUNE_MODES}, got {finetune_mode!r}")

        self.finetune_mode = finetune_mode

        kwargs = dict(
            in_channels=1,
            out_channels=14,
            feature_size=48,
            spatial_dims=3,
            use_checkpoint=use_checkpoint,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.1,
        )
        sig = inspect.signature(SwinUNETR.__init__)
        if "img_size" in sig.parameters:
            kwargs["img_size"] = tuple(img_size)
        if "use_v2" in sig.parameters:
            kwargs["use_v2"] = True
        self.backbone = SwinUNETR(**kwargs)

        ckpt = self._resolve_pretrained(pretrained_path)
        if ckpt is not None and ckpt.is_file():
            sd = self._load_voco_state_dict(ckpt)
            missing, _ = self.backbone.load_state_dict(sd, strict=False)
            swin_missing = [k for k in missing if k.startswith("swinViT")]
            if swin_missing:
                raise RuntimeError(f"Missing swinViT keys when loading VOCO: {swin_missing[:5]}")
            print(f"[VocoSwinEncoder] Loaded VOCO from {ckpt}")
        else:
            print("[VocoSwinEncoder] WARNING: pretrained VOCO checkpoint not found; using random init")

        if finetune_mode == "probe":
            self._freeze(self.backbone)
        elif finetune_mode == "lora":
            self._freeze(self.backbone)
            wrapped = apply_lora_to_swin(self.backbone.swinViT, rank=lora_rank, alpha=lora_alpha)
            if wrapped == 0:
                raise RuntimeError("LoRA wrapped 0 layers. Check SwinUNETR structure.")
            print(
                f"[VocoSwinEncoder] LoRA mode: wrapped={wrapped}, rank={lora_rank}, "
                f"alpha={lora_alpha}, trainable_lora={count_lora_params(self):,}"
            )
        else:
            self._unfreeze(self.backbone)

    @staticmethod
    def _resolve_pretrained(pretrained_path: str | Path | None) -> Path | None:
        if pretrained_path is not None:
            return Path(pretrained_path)
        return None

    @staticmethod
    def _load_voco_state_dict(path: Path) -> OrderedDict[str, torch.Tensor]:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "state_dict" in obj:
            obj = obj["state_dict"]
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k, v in obj.items():
            if not isinstance(v, torch.Tensor):
                continue
            nk = k
            for prefix in ("module.", "net."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix):]
            out[nk] = v
        return out

    @staticmethod
    def _freeze(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = False

    @staticmethod
    def _unfreeze(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = True

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.swinViT(x)
        deepest = features[-1]
        return F.adaptive_avg_pool3d(deepest, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_embedding(x)
