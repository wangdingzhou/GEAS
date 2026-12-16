from __future__ import annotations

import math
from typing import Optional

import numpy as np
import scipy.ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


def _per_class_boundary_band(gt: torch.Tensor, num_classes: int, k_iter: int) -> torch.Tensor:
    B, H, W = gt.shape
    device = gt.device

    pad = 1
    band_total = torch.zeros((B, H, W), dtype=torch.float32, device=device)
    for c in range(num_classes):
        bin_c = (gt == c).float().unsqueeze(1)
        for _ in range(k_iter):
            dilated = F.max_pool2d(bin_c, kernel_size=3, stride=1, padding=pad)
            eroded = -F.max_pool2d(-bin_c, kernel_size=3, stride=1, padding=pad)
            band_diff = (dilated - eroded).clamp(0, 1)
            bin_c = dilated
            band_total = band_total + band_diff.squeeze(1).clamp(0, 1)
    return (band_total > 0).float()


def _ring_mask(gt: torch.Tensor, num_classes: int, k_iter: int) -> torch.Tensor:
    B, H, W = gt.shape
    device = gt.device
    pad = 1
    band_total = torch.zeros((B, H, W), dtype=torch.float32, device=device)
    for c in range(num_classes):
        bin_c = (gt == c).float().unsqueeze(1)
        for _ in range(k_iter):
            dilated = F.max_pool2d(bin_c, kernel_size=3, stride=1, padding=pad)
            eroded = -F.max_pool2d(-bin_c, kernel_size=3, stride=1, padding=pad)
            band_total = band_total + (dilated - eroded).clamp(0, 1).squeeze(1)
            bin_c = dilated
    return (band_total > 0).float()


def _label_cc_8conn(bin_mask: torch.Tensor) -> torch.Tensor:
    B, H, W = bin_mask.shape
    device = bin_mask.device
    structure = np.ones((3, 3), dtype=np.uint8)
    out = np.zeros((B, H, W), dtype=np.int64)
    bin_np = bin_mask.detach().cpu().numpy().astype(bool)
    for b in range(B):
        labeled, _ = scipy.ndimage.label(bin_np[b], structure=structure)
        out[b] = labeled
    return torch.from_numpy(out).to(device)


class BDiceV2Loss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        boundary_weight_type: str = "gate_closed",
        *,
        smooth_factor: float = 0.05,
        dice_smooth: float = 0.05,
        ignore_index: int = 255,

        alpha: float = 3.0,
        a_min: int = 25,
        ema_beta: float = 0.9,
        ema_warmup_steps: int = 100,
        eps: float = 1e-6,
        k_main: int = 3,

        k_thin: int = 2,
        k_medium: int = 5,
        k_thick: int = 10,
        w_thin: float = 3.0,
        w_medium_thin: float = 2.0,
        w_thick_medium: float = 1.0,

        ramp_frac: float = 0.3,
        total_steps: int = 1,

        dual_label: bool = False,

        band_class_weights: Optional[dict] = None,
    ):
        super().__init__()
        if boundary_weight_type not in {"gate_closed", "per_cc_entropy", "ring_difference"}:
            raise ValueError(f"Unknown boundary_weight_type={boundary_weight_type!r}")
        self.num_classes = int(num_classes)
        self.boundary_weight_type = boundary_weight_type
        self.smooth_factor = float(smooth_factor)
        self.dice_smooth = float(dice_smooth)
        self.ignore_index = int(ignore_index)


        self.alpha = float(alpha)
        self.a_min = int(a_min)
        self.ema_beta = float(ema_beta)
        self.ema_warmup_steps = int(ema_warmup_steps)
        self.eps = float(eps)
        self.k_main = int(k_main)


        self.k_thin = int(k_thin)
        self.k_medium = int(k_medium)
        self.k_thick = int(k_thick)
        self.w_thin = float(w_thin)
        self.w_medium_thin = float(w_medium_thin)
        self.w_thick_medium = float(w_thick_medium)


        self.ramp_frac = float(ramp_frac)
        self.total_steps = int(total_steps)

        self.dual_label = bool(dual_label)


        cw = torch.ones(self.num_classes)
        if band_class_weights:
            for cls_idx, mult in band_class_weights.items():
                cw[int(cls_idx)] = float(mult)
        self.register_buffer("band_cw", cw)
        self.band_class_weights = {int(k): float(v) for k, v in (band_class_weights or {}).items()}


        self.register_buffer("ema_mu_H", torch.full((1,), float("nan")))
        self.register_buffer("ema_sigma_H", torch.full((1,), float("nan")))
        self.register_buffer("ema_step", torch.zeros(1, dtype=torch.long))


    def _lambda_at(self, global_step: int) -> float:
        if self.boundary_weight_type == "gate_closed":
            return 0.0
        denom = max(1, int(self.ramp_frac * self.total_steps))
        return min(1.0, float(global_step) / float(denom))

    def _soft_ce_per_pixel(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.smooth_factor,
            reduction="none",
        )

    def _soft_ce_full(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.smooth_factor,
        )

    def _dice_full(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        targets_clamped = targets.clamp(0, num_classes - 1)
        targets_one_hot = F.one_hot(targets_clamped, num_classes).permute(0, 3, 1, 2).float()
        valid = (targets != self.ignore_index).unsqueeze(1).float()
        probs = F.softmax(logits, dim=1)
        inter = (probs * targets_one_hot * valid).sum(dim=(2, 3))
        union = (probs * valid).sum(dim=(2, 3)) + (targets_one_hot * valid).sum(dim=(2, 3))
        dice = (2 * inter + self.dice_smooth) / (union + self.dice_smooth)
        return 1.0 - dice.mean()


    @torch.no_grad()
    def _per_cc_weights(
        self, logits: torch.Tensor, band: torch.Tensor, targets_ce: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        B, C, H, W = logits.shape
        device = logits.device

        probs = F.softmax(logits, dim=1)
        H_xy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)


        H_xy_np = H_xy.detach().cpu().numpy()

        w_pixel = torch.zeros((B, H, W), dtype=torch.float32, device=device)


        cc_meta: list[tuple[int, torch.Tensor, float, float, bool]] = []

        for c in range(self.num_classes):
            class_band = band * (targets_ce == c).float()
            if class_band.sum() == 0:
                continue
            labels = _label_cc_8conn(class_band)
            labels_np = labels.detach().cpu().numpy()
            for b in range(B):
                lbl_b_np = labels_np[b]
                unique_ids = np.unique(lbl_b_np)
                unique_ids = unique_ids[unique_ids != 0]
                if unique_ids.size == 0:
                    continue


                objects = scipy.ndimage.find_objects(lbl_b_np)
                H_xy_b_np = H_xy_np[b]
                lbl_b_gpu = labels[b]
                for cc_id in unique_ids.tolist():
                    obj = objects[cc_id - 1]
                    if obj is None:
                        continue
                    ys, xs = obj

                    sub_lbl = lbl_b_np[ys, xs]
                    sub_H = H_xy_b_np[ys, xs]
                    cc_pixels_mask = (sub_lbl == cc_id)
                    area = int(np.count_nonzero(cc_pixels_mask))
                    if area == 0:
                        continue
                    H_cc = float(sub_H[cc_pixels_mask].mean())


                    touches_edge = bool(
                        ys.start == 0 or ys.stop == H
                        or xs.start == 0 or xs.stop == W
                    )
                    cc_mask = (lbl_b_gpu == cc_id)
                    cc_meta.append((b, cc_mask, float(area), H_cc, touches_edge))


        H_CC_list = [h for (_, _, _, h, _) in cc_meta]
        if H_CC_list:
            mu_batch = sum(H_CC_list) / len(H_CC_list)
            var_batch = sum((h - mu_batch) ** 2 for h in H_CC_list) / max(1, len(H_CC_list))
            sigma_batch = math.sqrt(var_batch)
            step = int(self.ema_step.item())
            if step < self.ema_warmup_steps:
                mu_H = mu_batch
                sigma_H = sigma_batch
            elif math.isnan(self.ema_mu_H.item()):
                mu_H = mu_batch
                sigma_H = sigma_batch
            else:
                beta = self.ema_beta
                mu_H = beta * self.ema_mu_H.item() + (1 - beta) * mu_batch
                sigma_H = beta * self.ema_sigma_H.item() + (1 - beta) * sigma_batch
            self.ema_mu_H.fill_(mu_H)
            self.ema_sigma_H.fill_(sigma_H)
            self.ema_step.add_(1)


        stats: dict = {
            "cc_count": len(cc_meta),
            "cc_area_min": 0,
            "cc_area_mean": 0.0,
            "cc_area_max": 0,
            "cc_area_below_amin_count": 0,
            "cc_H_batch_mean": float(mu_batch) if H_CC_list else 0.0,
            "cc_H_batch_std": float(sigma_batch) if H_CC_list else 0.0,
            "cc_w_min": 0.0,
            "cc_w_mean": 0.0,
            "cc_w_max": 0.0,

            "cc_w_lt_01_count": 0,
            "cc_w_lt_01_frac": 0.0,

            "cc_cross_boundary_count": int(sum(1 for (_, _, _, _, e) in cc_meta if e)),
            "cc_cross_boundary_frac": 0.0,

            "ema_mu_H": float(self.ema_mu_H.item()),
            "ema_sigma_H": float(self.ema_sigma_H.item()),
            "ema_step": int(self.ema_step.item()),
            "ema_warmup": int(int(self.ema_step.item()) < self.ema_warmup_steps),
        }
        if cc_meta:
            areas = [a for (_, _, a, _, _) in cc_meta]
            stats["cc_area_min"] = int(min(areas))
            stats["cc_area_mean"] = float(sum(areas) / len(areas))
            stats["cc_area_max"] = int(max(areas))
            stats["cc_area_below_amin_count"] = int(sum(1 for a in areas if a < self.a_min))
            stats["cc_cross_boundary_frac"] = float(stats["cc_cross_boundary_count"] / len(cc_meta))


        if not H_CC_list or math.isnan(self.ema_mu_H.item()):
            return band.float(), stats

        mu_H = self.ema_mu_H.item()
        sigma_H = self.ema_sigma_H.item()


        w_vals: list[float] = []
        budget_vals: list[float] = []
        for (b, cc_mask, area, H_cc, _touches_edge) in cc_meta:
            a_eff = max(area, self.a_min)
            z = (H_cc - mu_H) / (sigma_H + self.eps)
            sig = 1.0 / (1.0 + math.exp(-z))
            w_cc_val = (1.0 + self.alpha * sig) / float(a_eff)
            w_pixel[b][cc_mask] = w_cc_val
            w_vals.append(w_cc_val)
            budget_vals.append(1.0 + self.alpha * sig)

        if w_vals:
            stats["cc_w_min"] = float(min(w_vals))
            stats["cc_w_mean"] = float(sum(w_vals) / len(w_vals))
            stats["cc_w_max"] = float(max(w_vals))


            stats["cc_w_lt_01_count"] = int(sum(1 for w in w_vals if w < 0.1))
            stats["cc_w_lt_01_frac"] = float(stats["cc_w_lt_01_count"] / len(w_vals))

            stats["cc_budget_min"] = float(min(budget_vals))
            stats["cc_budget_mean"] = float(sum(budget_vals) / len(budget_vals))
            stats["cc_budget_max"] = float(max(budget_vals))


            n = len(budget_vals)
            bins = 10
            if n <= 1:
                stats["cc_budget_entropy_norm"] = 0.0
            else:
                b_min = min(budget_vals)
                b_max = max(budget_vals)
                if b_max - b_min <= 1e-9:

                    stats["cc_budget_entropy_norm"] = 0.0
                else:
                    hist = [0] * bins
                    for bv in budget_vals:
                        idx = min(bins - 1, int((bv - b_min) / (b_max - b_min) * bins))
                        hist[idx] += 1
                    ent = 0.0
                    for h in hist:
                        if h > 0:
                            p = h / n
                            ent -= p * math.log(p)
                    stats["cc_budget_entropy_norm"] = float(ent / math.log(min(bins, n)))
        return w_pixel, stats

    @torch.no_grad()
    def _ring_difference_weights(
        self, gt_for_trimap: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        thin = _ring_mask(gt_for_trimap, self.num_classes, self.k_thin)
        medium = _ring_mask(gt_for_trimap, self.num_classes, self.k_medium)
        thick = _ring_mask(gt_for_trimap, self.num_classes, self.k_thick)
        ring1 = thin
        ring2 = medium * (1.0 - thin)
        ring3 = thick * (1.0 - medium)
        w_pixel = (
            self.w_thin * ring1
            + self.w_medium_thin * ring2
            + self.w_thick_medium * ring3
        )
        return w_pixel, ring1, ring2, ring3


    def forward(
        self,
        logits: torch.Tensor,
        targets_ce: torch.Tensor,
        global_step: int = 0,
        *,
        gt_complete: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:

        if self.ema_mu_H.device != logits.device:
            self.ema_mu_H = self.ema_mu_H.to(logits.device)
            self.ema_sigma_H = self.ema_sigma_H.to(logits.device)
            self.ema_step = self.ema_step.to(logits.device)


        l_softce_full = self._soft_ce_full(logits, targets_ce)
        l_dice_full = self._dice_full(logits, targets_ce)
        l_main = l_softce_full + l_dice_full


        lam = self._lambda_at(global_step)
        diag = {
            "l_main": float(l_main.detach().item()),
            "l_softce_full": float(l_softce_full.detach().item()),
            "l_dice_full": float(l_dice_full.detach().item()),
            "lambda_t": float(lam),
            "l_boundary": 0.0,
            "n_band": 0,
            "n_band_valid": 0,
            "boundary_weight_type": self.boundary_weight_type,
        }
        if self.boundary_weight_type == "gate_closed" or lam == 0.0:
            return l_main, diag


        gt_for_trimap = gt_complete if (self.dual_label and gt_complete is not None) else targets_ce


        if self.boundary_weight_type == "per_cc_entropy":

            band = _per_class_boundary_band(gt_for_trimap, self.num_classes, self.k_main)


            valid_ce = (targets_ce != self.ignore_index).float()
            band_valid = band * valid_ce
            w_pixel, cc_stats = self._per_cc_weights(logits, band_valid, targets_ce)
            diag.update(cc_stats)
            n_band = int(band.sum().item())
            n_band_valid = int(band_valid.sum().item())
        elif self.boundary_weight_type == "ring_difference":


            w_pixel, ring1, ring2, ring3 = self._ring_difference_weights(gt_for_trimap)

            valid_ce = (targets_ce != self.ignore_index).float()
            w_pixel = w_pixel * valid_ce


            if self.band_class_weights:
                t_clamped = targets_ce.clamp(0, self.num_classes - 1)
                mult = self.band_cw.to(w_pixel.device)[t_clamped]
                w_pixel = w_pixel * mult
                diag["band_boosted_pix"] = int((mult > 1.0).sum().item())
            n_band = int((w_pixel > 0).sum().item())
            n_band_valid = n_band


            ring1_v = (ring1 * valid_ce).sum().item()
            ring2_v = (ring2 * valid_ce).sum().item()
            ring3_v = (ring3 * valid_ce).sum().item()
            diag["ring1_pix"] = int(ring1.sum().item())
            diag["ring2_pix"] = int(ring2.sum().item())
            diag["ring3_pix"] = int(ring3.sum().item())
            diag["ring1_pix_valid"] = int(ring1_v)
            diag["ring2_pix_valid"] = int(ring2_v)
            diag["ring3_pix_valid"] = int(ring3_v)
        else:
            raise RuntimeError(f"Unreachable: boundary_weight_type={self.boundary_weight_type!r}")


        if n_band_valid == 0:

            l_boundary = torch.zeros((), device=logits.device, dtype=l_main.dtype)
        else:
            ce_per_pixel = self._soft_ce_per_pixel(logits, targets_ce)
            weighted = w_pixel * ce_per_pixel

            B = logits.shape[0]
            per_image_loss = torch.zeros(B, device=logits.device, dtype=l_main.dtype)
            for b in range(B):
                n_b = float(w_pixel[b].gt(0).sum().item())
                if n_b > 0:
                    per_image_loss[b] = weighted[b].sum() / n_b
            l_boundary = per_image_loss.mean()

        diag["l_boundary"] = float(l_boundary.detach().item())
        diag["n_band"] = n_band
        diag["n_band_valid"] = n_band_valid

        loss = l_main + lam * l_boundary
        diag["loss_total"] = float(loss.detach().item())
        return loss, diag


__all__ = ["BDiceV2Loss"]
