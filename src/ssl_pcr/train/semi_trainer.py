from __future__ import annotations

import csv
import copy
import contextlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from ssl_pcr.models.semi_head import SemiMultiLabelModel


class SemiSupervisedTrainer:
    def __init__(
        self,
        model: SemiMultiLabelModel,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        label_cols: list[str],
        output_dir: str | Path,
        lr: float = 1e-3,
        lr_encoder: float | None = None,
        weight_decay: float = 1e-4,
        max_epochs: int = 80,
        patience: int = 20,
        grad_clip: float = 1.0,
        ema_decay: float = 0.99,
        pseudo_threshold: float = 0.80,
        pseudo_temperature: float = 1.0,
        lambda_unsup: float = 0.5,
        rampup_epochs: int = 15,
        pos_weight: torch.Tensor | None = None,
        device: str | None = None,
        use_amp: bool = True,
    ) -> None:
        self.model = model
        self.teacher = copy.deepcopy(model)
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.label_cols = label_cols

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.ema_decay = ema_decay
        self.pseudo_threshold = pseudo_threshold
        self.pseudo_temperature = pseudo_temperature
        self.lambda_unsup = lambda_unsup
        self.rampup_epochs = max(0, int(rampup_epochs))
        self.pos_weight = pos_weight

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = self.model.to(self.device)
        self.teacher = self.teacher.to(self.device)
        if self.pos_weight is not None:
            self.pos_weight = self.pos_weight.to(self.device)

        self.optimizer = self._build_optimizer(lr=lr, lr_encoder=lr_encoder, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max_epochs, eta_min=1e-6)

        self.use_amp = use_amp and self.device.type == "cuda"
        self.scaler = self._build_grad_scaler()

        self.history: list[dict[str, Any]] = []
        self.best_val_auc = -1.0
        self.best_epoch = -1
        self.no_improve_count = 0

    def _build_grad_scaler(self):
        amp_mod = getattr(torch, "amp", None)
        if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
            return amp_mod.GradScaler("cuda", enabled=self.use_amp)
        return torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def _autocast_ctx(self):
        if not self.use_amp:
            return contextlib.nullcontext()
        amp_mod = getattr(torch, "amp", None)
        if amp_mod is not None and hasattr(amp_mod, "autocast"):
            return amp_mod.autocast(device_type=self.device.type, enabled=True)
        return torch.cuda.amp.autocast(enabled=True)

    def _build_optimizer(self, lr: float, lr_encoder: float | None, weight_decay: float) -> torch.optim.Optimizer:
        if lr_encoder is None:
            return torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=lr,
                weight_decay=weight_decay,
            )

        encoder_params = list(self.model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_params}
        enc_trainable = [p for p in encoder_params if p.requires_grad]
        head_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in encoder_ids]

        groups = []
        if enc_trainable:
            groups.append({"params": enc_trainable, "lr": lr_encoder, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": lr, "weight_decay": weight_decay})
        if not groups:
            raise ValueError("No trainable parameters found")
        return torch.optim.AdamW(groups)

    @torch.no_grad()
    def _update_teacher(self) -> None:
        d = self.ema_decay
        for t_param, s_param in zip(self.teacher.parameters(), self.model.parameters()):
            t_param.data.mul_(d).add_(s_param.data, alpha=1.0 - d)

    def _supervised_factual_loss(
        self,
        out: dict[str, torch.Tensor],
        arm: torch.Tensor,
        label: torch.Tensor,
        label_mask: torch.Tensor,
    ) -> torch.Tensor:
        arm_f = arm.float().unsqueeze(1)
        factual_logits = out["logit0"] * (1.0 - arm_f) + out["logit1"] * arm_f
        if self.pos_weight is not None:
            per_elem = F.binary_cross_entropy_with_logits(
                factual_logits,
                label,
                reduction="none",
                pos_weight=self.pos_weight,
            )
        else:
            per_elem = F.binary_cross_entropy_with_logits(factual_logits, label, reduction="none")
        per_elem = per_elem * label_mask
        denom = torch.clamp(label_mask.sum(), min=1.0)
        return per_elem.sum() / denom

    @torch.no_grad()
    def _pseudo_targets(
        self,
        teacher_out: dict[str, torch.Tensor],
        arm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        arm_f = arm.float().unsqueeze(1)
        counter_logits = teacher_out["logit1"] * (1.0 - arm_f) + teacher_out["logit0"] * arm_f
        temp = max(self.pseudo_temperature, 1e-6)
        counter_prob = torch.sigmoid(counter_logits / temp)
        pseudo_hard = (counter_prob > 0.5).float()
        conf = ((counter_prob >= self.pseudo_threshold) | (counter_prob <= (1.0 - self.pseudo_threshold))).float()
        return pseudo_hard, conf, counter_prob

    def _rampup_weight(self, epoch: int) -> float:
        if self.rampup_epochs <= 0:
            return self.lambda_unsup
        t = min(1.0, max(0.0, float(epoch) / float(self.rampup_epochs)))
        ramp = math.exp(-5.0 * (1.0 - t) * (1.0 - t))
        return self.lambda_unsup * ramp

    def _unsup_counterfactual_loss(
        self,
        student_out: dict[str, torch.Tensor],
        arm: torch.Tensor,
        pseudo_hard: torch.Tensor,
        conf: torch.Tensor,
        soft_target: torch.Tensor,
    ) -> torch.Tensor:
        arm_f = arm.float().unsqueeze(1)
        counter_logits = student_out["logit1"] * (1.0 - arm_f) + student_out["logit0"] * arm_f
        # Mix hard pseudo labels and calibrated soft targets for better consistency.
        mixed_target = 0.5 * pseudo_hard + 0.5 * soft_target
        per_elem = F.binary_cross_entropy_with_logits(counter_logits, mixed_target, reduction="none")
        per_elem = per_elem * conf
        denom = torch.clamp(conf.sum(), min=1.0)
        return per_elem.sum() / denom

    @staticmethod
    def _binary_acc_triplet(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> tuple[float, float, float]:
        if y_true.size == 0:
            return float("nan"), float("nan"), float("nan")
        y_pred = (y_prob >= thr).astype(np.int64)
        y_true_i = y_true.astype(np.int64)
        acc_all = float((y_pred == y_true_i).mean())

        pos_mask = y_true_i == 1
        neg_mask = y_true_i == 0
        acc_pos = float((y_pred[pos_mask] == 1).mean()) if np.any(pos_mask) else float("nan")
        acc_neg = float((y_pred[neg_mask] == 0).mean()) if np.any(neg_mask) else float("nan")
        return acc_all, acc_pos, acc_neg

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()

        total_loss = 0.0
        total_sup = 0.0
        total_unsup = 0.0
        total_conf_rate = 0.0
        total_unsup_weight = 0.0
        n_batches = 0
        unsup_weight = self._rampup_weight(epoch)
        train_y_true: list[np.ndarray] = []
        train_y_prob: list[np.ndarray] = []

        for batch in self.train_loader:
            image_weak = batch["image_weak"].to(self.device, non_blocking=True)
            image_strong = batch["image_strong"].to(self.device, non_blocking=True)
            arm = batch["arm"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)
            label_mask = batch["label_mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                with self._autocast_ctx():
                    t_out = self.teacher(image_weak)
                pseudo_hard, conf, pseudo_soft = self._pseudo_targets(t_out, arm)

            with self._autocast_ctx():
                s_out = self.model(image_strong)
                sup_loss = self._supervised_factual_loss(s_out, arm, label, label_mask)
                unsup_loss = self._unsup_counterfactual_loss(s_out, arm, pseudo_hard, conf, pseudo_soft)
                loss = sup_loss + unsup_weight * unsup_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {n_batches + 1}")

            with torch.no_grad():
                arm_f = arm.float().unsqueeze(1)
                factual_prob = s_out["prob0"] * (1.0 - arm_f) + s_out["prob1"] * arm_f
                label0 = label[:, 0]
                mask0 = label_mask[:, 0] > 0.5
                if mask0.any():
                    train_y_true.append(label0[mask0].detach().cpu().numpy())
                    train_y_prob.append(factual_prob[:, 0][mask0].detach().cpu().numpy())

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self._update_teacher()

            total_loss += float(loss.item())
            total_sup += float(sup_loss.item())
            total_unsup += float(unsup_loss.item())
            total_conf_rate += float(conf.mean().item())
            total_unsup_weight += float(unsup_weight)
            n_batches += 1

        if train_y_true:
            y_true = np.concatenate(train_y_true, axis=0)
            y_prob = np.concatenate(train_y_prob, axis=0)
            acc_all, acc_pos, acc_neg = self._binary_acc_triplet(y_true, y_prob, thr=0.5)
        else:
            acc_all, acc_pos, acc_neg = float("nan"), float("nan"), float("nan")

        return {
            "loss": total_loss / max(n_batches, 1),
            "sup_loss": total_sup / max(n_batches, 1),
            "unsup_loss": total_unsup / max(n_batches, 1),
            "conf_rate": total_conf_rate / max(n_batches, 1),
            "unsup_weight": total_unsup_weight / max(n_batches, 1),
            "acc": acc_all,
            "acc_pcr1": acc_pos,
            "acc_pcr0": acc_neg,
        }

    @staticmethod
    def _multilabel_auc_safe(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float]]:
        aucs: list[float] = []
        for i in range(y_true.shape[1]):
            yi = y_true[:, i]
            pi = y_prob[:, i]
            if len(np.unique(yi)) < 2:
                aucs.append(float("nan"))
                continue
            aucs.append(float(roc_auc_score(yi, pi)))
        macro = float(np.nanmean(np.array(aucs, dtype=float)))
        return macro, aucs

    @torch.no_grad()
    def _val_epoch(self) -> dict[str, float]:
        self.model.eval()

        all_labels = []
        all_probs = []
        all_y_true_bin = []
        all_y_prob_bin = []

        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            image = batch["image"].to(self.device, non_blocking=True)
            arm = batch["arm"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)
            label_mask = batch["label_mask"].to(self.device, non_blocking=True)

            with self._autocast_ctx():
                out = self.model(image)
                sup_loss = self._supervised_factual_loss(out, arm, label, label_mask)

            arm_f = arm.float().unsqueeze(1)
            factual_prob = out["prob0"] * (1.0 - arm_f) + out["prob1"] * arm_f

            label0 = label[:, 0]
            mask0 = label_mask[:, 0] > 0.5
            if mask0.any():
                all_y_true_bin.append(label0[mask0].cpu().numpy())
                all_y_prob_bin.append(factual_prob[:, 0][mask0].cpu().numpy())

            mask_rows = (label_mask.sum(dim=1) == label_mask.shape[1])
            if mask_rows.any():
                all_labels.append(label[mask_rows].cpu().numpy())
                all_probs.append(factual_prob[mask_rows].cpu().numpy())

            total_loss += float(sup_loss.item())
            n_batches += 1

        if all_labels:
            y_true = np.concatenate(all_labels, axis=0)
            y_prob = np.concatenate(all_probs, axis=0)
            macro_auc, per_label_auc = self._multilabel_auc_safe(y_true, y_prob)
        else:
            macro_auc = float("nan")
            per_label_auc = [float("nan")] * len(self.label_cols)

        if all_y_true_bin:
            y_true_bin = np.concatenate(all_y_true_bin, axis=0)
            y_prob_bin = np.concatenate(all_y_prob_bin, axis=0)
            acc_all, acc_pos, acc_neg = self._binary_acc_triplet(y_true_bin, y_prob_bin, thr=0.5)
        else:
            acc_all, acc_pos, acc_neg = float("nan"), float("nan"), float("nan")

        result = {
            "loss": total_loss / max(n_batches, 1),
            "macro_auc": macro_auc,
            "acc": acc_all,
            "acc_pcr1": acc_pos,
            "acc_pcr0": acc_neg,
        }
        for name, auc in zip(self.label_cols, per_label_auc):
            result[f"auc_{name}"] = auc
        return result

    def train(self) -> None:
        print(
            f"[trainer] device={self.device}, "
            f"trainable={self.model.trainable_params():,}, total={self.model.total_params():,}"
        )
        if self.pos_weight is not None:
            print(f"[trainer] pos_weight={self.pos_weight.detach().cpu().tolist()}")

        for epoch in range(1, self.max_epochs + 1):
            self.epoch = epoch
            t0 = time.time()
            tr = self._train_epoch(epoch=epoch)
            if not np.isfinite(tr["loss"]):
                raise FloatingPointError(f"Non-finite epoch loss at epoch {epoch}")
            va = self._val_epoch() if self.val_loader is not None else None
            self.scheduler.step()

            row = {"epoch": epoch}
            row.update({f"train_{k}": v for k, v in tr.items()})
            if va is not None:
                row.update({f"val_{k}": v for k, v in va.items()})
            self.history.append(row)

            if va is None:
                print(f"Epoch {epoch:03d}/{self.max_epochs} train_loss={tr['loss']:.4f} [{time.time()-t0:.1f}s]", flush=True)
                self._save_ckpt(f"epoch_{epoch:03d}.pt")
                self._save_history()
                continue

            val_auc = va["macro_auc"]
            val_loss = va["loss"]
            improved = np.isfinite(val_auc) and (val_auc > self.best_val_auc)
            if improved:
                self.best_val_auc = float(val_auc)
                self.best_epoch = epoch
                self.no_improve_count = 0
                self._save_ckpt("best.pt")
            else:
                self.no_improve_count += 1

            flag = " *" if improved else ""
            dt = time.time() - t0
            print(
                f"Epoch {epoch:03d}/{self.max_epochs} "
                f"train_loss={tr['loss']:.4f} sup={tr['sup_loss']:.4f} unsup={tr['unsup_loss']:.4f} "
                f"train_acc={tr['acc']:.4f} train_acc1={tr['acc_pcr1']:.4f} train_acc0={tr['acc_pcr0']:.4f} "
                f"w_u={tr['unsup_weight']:.3f} conf={tr['conf_rate']:.3f} "
                f"val_loss={va['loss']:.4f} val_macro_auc={val_auc:.4f} "
                f"val_acc={va['acc']:.4f} val_acc1={va['acc_pcr1']:.4f} val_acc0={va['acc_pcr0']:.4f}{flag} "
                f"[{dt:.1f}s]"
            )
            self._save_ckpt(f"epoch_{epoch:03d}.pt")
            self._save_history()

            if self.no_improve_count >= self.patience:
                print(f"[trainer] early stop at epoch={epoch}")
                break

        self._save_ckpt("last.pt")
        if self.val_loader is not None:
            print(f"[trainer] best val macro-AUC={self.best_val_auc:.4f} @ epoch={self.best_epoch}")

    def _save_ckpt(self, name: str) -> None:
        path = self.output_dir / name
        temp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": self.model.state_dict(),
                "teacher": self.teacher.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": self.epoch,
                "best_val_auc": self.best_val_auc,
                "best_epoch": self.best_epoch,
                "label_cols": self.label_cols,
            },
            temp,
        )
        temp.replace(path)

    def _save_history(self) -> None:
        if not self.history:
            return
        path = self.output_dir / "history.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            w.writeheader()
            w.writerows(self.history)
        print(f"[trainer] saved history: {path}")
