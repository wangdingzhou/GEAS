"""Training entry point for GEAS.

Supports LoveDA, ISPRS Potsdam, ISPRS Vaihingen and iSAID via
``config.dataset_type``.
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.amp import GradScaler
import torch.amp
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from dataset import LoveDADataset
from dataset_potsdam import PotsdamDataset
from dataset_vaihingen import VaihingenDataset
from dataset_isaid import ISAIDDataset
from model import get_model


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------

def get_dataset(cfg, split: str):
    dataset_type = cfg.get("dataset_type", "loveda")
    transform = (split == "train")
    split_name = "Train" if split == "train" else "Val"
    image_size = cfg.get("image_size", 512)
    input_norm = cfg.get("input_norm", "imagenet")

    if dataset_type == "potsdam":
        # split_preset must be explicit for Potsdam.
        split_preset = cfg.get("split_preset", None)
        if split_preset is None:
            raise ValueError(
                "Potsdam config MUST set split_preset explicitly. "
                "Valid values: 'adv_ms_eg' or 'mm_dino' (both 18/6)."
            )
        # dual_label applies to the train split only — val returns a 2-tuple
        # so evaluation code sees the standard (image, mask) pair.
        _dual_label = bool(cfg.get("dual_label", False)) and split == "train"
        return PotsdamDataset(
            samples_per_tile=cfg.get("samples_per_tile", 1),
            root=cfg.data_root, split=split, transform=transform,
            image_size=image_size, input_norm=input_norm,
            split_preset=split_preset,
            use_noBoundary_labels=bool(cfg.get("use_noBoundary_labels", False)),
            dual_label=_dual_label,
            photo_metric=bool(cfg.get("photo_metric", False)),
            pmd_brightness=int(cfg.get("pmd_brightness", 24)),
            pmd_contrast=tuple(cfg.get("pmd_contrast", [0.65, 1.35])),
            pmd_saturation=tuple(cfg.get("pmd_saturation", [0.65, 1.35])),
            pmd_hue=int(cfg.get("pmd_hue", 0)),
            cat_max_ratio=cfg.get("cat_max_ratio", None),
            scale_first=bool(cfg.get("scale_first", False)),
        )

    if dataset_type == "isaid":
        # iSAID patches are stored at 896x896. The training crop is image_size;
        # the train-time val pass keeps the native patch geometry through
        # val_image_size (defaults to image_size).
        return ISAIDDataset(
            root=cfg.data_root, split=split, transform=transform,
            image_size=(image_size if split == "train"
                        else int(cfg.get("val_image_size", image_size))),
            input_norm=input_norm,
            hflip=bool(cfg.get("hflip", True)),
            vflip=bool(cfg.get("vflip", True)),
            rotation=bool(cfg.get("rotation", True)),
            resize_scale=tuple(cfg.get("resize_scale", [0.5, 2.0])),
            photo_metric=bool(cfg.get("photo_metric", False)),
            pmd_brightness=int(cfg.get("pmd_brightness", 24)),
            pmd_contrast=tuple(cfg.get("pmd_contrast", [0.65, 1.35])),
            pmd_saturation=tuple(cfg.get("pmd_saturation", [0.65, 1.35])),
            pmd_hue=int(cfg.get("pmd_hue", 0)),
            cat_max_ratio=cfg.get("cat_max_ratio", None),
            scale_first=bool(cfg.get("scale_first", False)),
        )

    if dataset_type == "vaihingen":
        # Vaihingen split is the MM-DINO 12/4 preset.
        split_preset = cfg.get("split_preset", None)
        if split_preset is None:
            raise ValueError(
                "Vaihingen config MUST set split_preset explicitly ('mm_dino', 12/4). "
                "Refusing to train with an implicit default."
            )
        if split_preset != "mm_dino":
            raise ValueError(
                f"Vaihingen split_preset={split_preset!r} not allowed; "
                "the split is 'mm_dino' (12/4)."
            )
        _dual_label = bool(cfg.get("dual_label", False)) and split == "train"
        return VaihingenDataset(
            samples_per_tile=cfg.get("samples_per_tile", 1),
            root=cfg.data_root, split=split, transform=transform,
            image_size=image_size, input_norm=input_norm,
            split_preset=split_preset,
            use_noBoundary_labels=bool(cfg.get("use_noBoundary_labels", False)),
            dual_label=_dual_label,
            photo_metric=bool(cfg.get("photo_metric", False)),
            pmd_brightness=int(cfg.get("pmd_brightness", 24)),
            pmd_contrast=tuple(cfg.get("pmd_contrast", [0.65, 1.35])),
            pmd_saturation=tuple(cfg.get("pmd_saturation", [0.65, 1.35])),
            pmd_hue=int(cfg.get("pmd_hue", 0)),
            cat_max_ratio=cfg.get("cat_max_ratio", None),
            scale_first=bool(cfg.get("scale_first", False)),
        )

    return LoveDADataset(
        root=cfg.data_root, split=split_name, transform=transform,
        image_size=image_size, input_norm=input_norm,
        photo_metric=bool(cfg.get("photo_metric", False)),
        pmd_hue=int(cfg.get("pmd_hue", 0)),
        pmd_brightness=int(cfg.get("pmd_brightness", 10)),
        pmd_contrast=tuple(cfg.get("pmd_contrast", [0.8, 1.2])),
        pmd_saturation=tuple(cfg.get("pmd_saturation", [0.8, 1.2])),
        cat_max_ratio=cfg.get("cat_max_ratio", None),
        scale_first=bool(cfg.get("scale_first", False)),
    )


def get_dataset_class(cfg):
    dataset_type = cfg.get("dataset_type", "loveda")
    if dataset_type == "potsdam":
        return PotsdamDataset
    if dataset_type == "vaihingen":
        return VaihingenDataset
    if dataset_type == "isaid":
        return ISAIDDataset
    return LoveDADataset


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

class ModelEMA:
    """Exponential moving average of model parameters.

    Maintains a shadow copy whose params follow:
        ema_p = decay * ema_p + (1 - decay) * model_p
    Only trainable parameters are tracked; buffers are also copied for
    consistency at eval time.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995, device=None):
        import copy
        self.module = copy.deepcopy(model)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.device = device

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


class DiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
        if self.ignore_index >= 0:
            valid = (targets != self.ignore_index).unsqueeze(1).float()
        else:
            valid = torch.ones_like(targets, dtype=torch.float32).unsqueeze(1)
        probs = F.softmax(logits, dim=1)
        intersection = (probs * targets_one_hot * valid).sum(dim=(2, 3))
        union = (probs * valid).sum(dim=(2, 3)) + (targets_one_hot * valid).sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class SoftCrossEntropyLoss(nn.Module):
    """Cross-entropy with label smoothing.

    Thin wrapper around F.cross_entropy(label_smoothing=...); the smoothing
    mass is split uniformly across non-target classes.
    """
    def __init__(self, smooth_factor: float = 0.05, ignore_index: int = 255):
        super().__init__()
        self.smooth_factor = float(smooth_factor)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.smooth_factor,
        )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_confusion(preds: np.ndarray, targets: np.ndarray, num_classes: int, ignore_idx: int = -1) -> np.ndarray:
    if ignore_idx >= 0:
        valid = (targets >= 0) & (targets < num_classes) & (targets != ignore_idx)
    else:
        valid = (targets >= 0) & (targets < num_classes)
    confusion = np.bincount(
        num_classes * targets[valid].astype(int) + preds[valid].astype(int),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return confusion


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def build_optimizer(model, cfg):
    """AdamW parameter groups.

    LoRA+ (Hayou et al., 2024): when ``lora.lora_plus_lambda`` > 1, the LoRA
    B matrices use ``lr * lambda`` and the A matrices use ``lr``. Otherwise a
    single learning rate is used for all trainable parameters.
    """
    lora_cfg = cfg.get("lora", {})
    lora_plus_lambda = lora_cfg.get("lora_plus_lambda", None)
    lr = cfg.get("lr", 1.5e-4)
    wd = cfg.get("weight_decay", 0.05)

    if lora_plus_lambda and lora_plus_lambda > 1:
        lora_A_params = []
        lora_B_params = []
        alpha_params = []
        lora_other_params = []
        decoder_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_sem_A" in name or "lora_str_A" in name:
                lora_A_params.append(param)
            elif "lora_sem_B" in name or "lora_str_B" in name:
                lora_B_params.append(param)
            elif "alpha_sem" in name or "alpha_str" in name:
                alpha_params.append(param)
            elif "spatial_conv" in name:
                lora_other_params.append(param)
            else:
                decoder_params.append(param)
        param_groups = [
            {"params": lora_A_params, "lr": lr, "weight_decay": 0.0},
            {"params": lora_B_params, "lr": lr * lora_plus_lambda, "weight_decay": 0.0},
            {"params": alpha_params, "lr": lr, "weight_decay": 0.0},
            {"params": lora_other_params, "lr": lr, "weight_decay": 0.0},
            {"params": decoder_params, "lr": lr, "weight_decay": wd},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=lr)
        print(f"LoRA+ enabled: lambda={lora_plus_lambda}, A_lr={lr}, B_lr={lr * lora_plus_lambda}")
        return optimizer

    lora_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in ("lora", "ssd", "alpha_sem", "alpha_str", "spatial_conv")):
            lora_params.append(param)
        else:
            decoder_params.append(param)
    param_groups = [
        {"params": lora_params, "weight_decay": 0.0},
        {"params": decoder_params, "weight_decay": wd},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def train(cfg):
    dataset_cls = get_dataset_class(cfg)
    num_classes = cfg.get("num_classes", 7)

    # ---- Seeding ----
    if bool(cfg.get("seed_everything", False)):
        seed_cfg = cfg.get("seed", None)
        seed = int(seed_cfg) if seed_cfg is not None else 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        print(f"[seed] seed_everything ON: seed={seed}")

    # ---- Data ----
    train_dataset = get_dataset(cfg, "train")
    val_dataset = get_dataset(cfg, "val")

    nw = cfg.get("num_workers", 4)
    bs = cfg.get("batch_size", 4)
    train_loader = DataLoader(
        train_dataset, batch_size=bs, shuffle=True, num_workers=nw,
        pin_memory=True, drop_last=True, persistent_workers=nw > 0,
        prefetch_factor=4 if nw > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=True,
    )

    # ---- Model ----
    model = get_model(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device: {device}")

    # ---- Optimizer ----
    optimizer = build_optimizer(model, cfg)

    # ---- Loss ----
    # The val loader always uses 255 as the ignore index; datasets emit
    # ignore=255 for invalid pixels.
    ignore_index = 255
    loss_type = cfg.get("loss_type", "ce_plus_dice")

    if loss_type == "soft_ce_plus_dice":
        soft_smooth = float(cfg.get("soft_ce_smooth", 0.05))
        ce_loss_fn = SoftCrossEntropyLoss(smooth_factor=soft_smooth, ignore_index=ignore_index)
        dice_smooth = float(cfg.get("dice_smooth", 0.05))
        dice_loss_fn = DiceLoss(ignore_index=ignore_index, smooth=dice_smooth)
        print(f"Loss: SoftCE(smooth={soft_smooth}) + Dice(smooth={dice_smooth})")
    elif loss_type == "soft_ce_plus_bdice_v2":
        # BoundaryDice-v2: L_main + lambda(t) * L_boundary.
        # boundary_weight_type selects the boundary weighting:
        #   "gate_closed"      — lambda=0, w=1 (reduces to the baseline)
        #   "per_cc_entropy"   — per-connected-component entropy weighting
        #   "ring_difference"  — three-granularity ring-difference weights
        from bdice_v2 import BDiceV2Loss
        bwt = str(cfg.get("boundary_weight_type", "gate_closed"))
        soft_smooth = float(cfg.get("soft_ce_smooth", 0.05))
        dice_smooth = float(cfg.get("dice_smooth", 0.05))
        _epochs = int(cfg.get("epochs", 50))
        _grad_accum = int(cfg.get("grad_accum_steps", 1))
        _steps_per_epoch = max(1, len(train_loader) // _grad_accum)
        _total_steps = _steps_per_epoch * _epochs
        bdice_v2_loss_fn = BDiceV2Loss(
            num_classes=int(cfg.get("num_classes", 7)),
            boundary_weight_type=bwt,
            smooth_factor=soft_smooth,
            dice_smooth=dice_smooth,
            ignore_index=ignore_index,
            alpha=float(cfg.get("bdice_v2_alpha", 3.0)),
            a_min=int(cfg.get("bdice_v2_a_min", 25)),
            ema_beta=float(cfg.get("bdice_v2_ema_beta", 0.9)),
            ema_warmup_steps=int(cfg.get("bdice_v2_ema_warmup_steps", 100)),
            eps=float(cfg.get("bdice_v2_eps", 1e-6)),
            k_main=int(cfg.get("bdice_v2_k_main", 3)),
            k_thin=int(cfg.get("bdice_v2_k_thin", 2)),
            k_medium=int(cfg.get("bdice_v2_k_medium", 5)),
            k_thick=int(cfg.get("bdice_v2_k_thick", 10)),
            w_thin=float(cfg.get("bdice_v2_w_thin", 3.0)),
            w_medium_thin=float(cfg.get("bdice_v2_w_medium_thin", 2.0)),
            w_thick_medium=float(cfg.get("bdice_v2_w_thick_medium", 1.0)),
            ramp_frac=float(cfg.get("bdice_v2_ramp_frac", 0.3)),
            total_steps=_total_steps,
            dual_label=bool(cfg.get("dual_label", False)),
            band_class_weights=cfg.get("bdice_v2_band_class_weights", None),
        )
        ce_loss_fn = None
        dice_loss_fn = None
        print(f"Loss: BDiceV2(type={bwt}, alpha={cfg.get('bdice_v2_alpha', 3.0)}, "
              f"total_steps={_total_steps}, dual_label={bool(cfg.get('dual_label', False))})")
    else:
        cw = cfg.get("class_weights", None)
        if cw is not None:
            cw = torch.tensor(cw, dtype=torch.float32).to(device)
            print(f"Class weights: {cw.tolist()}")
        ce_loss_fn = nn.CrossEntropyLoss(weight=cw, ignore_index=ignore_index)
        dice_loss_fn = DiceLoss(ignore_index=ignore_index)
        print("Loss: CE + Dice")
    dice_weight = cfg.get("dice_weight", 1.0)

    # ---- Scheduler ----
    epochs = cfg.get("epochs", 50)
    grad_accum_steps = cfg.get("grad_accum_steps", 1)
    grad_clip_norm = cfg.get("grad_clip_norm", 1.0)
    if grad_clip_norm is None or grad_clip_norm <= 0:
        grad_clip_norm = None
        print("[Grad clip] disabled")
    else:
        print(f"[Grad clip] max_norm={grad_clip_norm}")
    warmup = cfg.get("warmup_iters", 1000)
    steps_per_epoch = len(train_loader) // grad_accum_steps
    total_steps = steps_per_epoch * epochs

    scheduler_type = cfg.get("scheduler", "lambda")
    if scheduler_type == "cosine_anneal":
        eta_min = float(cfg.get("eta_min", 1.0e-7))
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
        warmup_scheduler = LinearLR(
            optimizer, start_factor=1e-3, end_factor=1.0,
            total_iters=max(1, warmup),
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - warmup), eta_min=eta_min,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[max(1, warmup)],
        )
        print(f"Scheduler: cosine_anneal (T_max={total_steps - warmup}, "
              f"eta_min={eta_min}, warmup={warmup})")
    else:
        def _lr_lambda(step: int) -> float:
            if step >= total_steps:
                return 0.0
            warmup_factor = min(1.0, step / max(1, warmup))
            decay_factor = max(0.0, (1.0 - step / total_steps)) ** 0.9
            return warmup_factor * decay_factor

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        print(f"Scheduler: lambda (poly decay 0.9, warmup={warmup}, "
              f"total_steps={total_steps})")

    # ---- AMP ----
    use_amp = cfg.get("fp16", True)
    scaler = GradScaler("cuda", enabled=use_amp)

    # ---- EMA ----
    ema_cfg = cfg.get("ema", {})
    ema_enabled = ema_cfg.get("enabled", False)
    ema_decay = ema_cfg.get("decay", 0.9995)
    ema_start_step = ema_cfg.get("start_step", 0)
    ema = ModelEMA(model, decay=ema_decay, device=device) if ema_enabled else None
    if ema_enabled:
        print(f"EMA enabled: decay={ema_decay}, start_step={ema_start_step}")

    val_every = int(cfg.get("val_every", 2))
    best_save_min_epoch = int(cfg.get("best_save_min_epoch", 1))

    # ---- TensorBoard / output ----
    log_dir = cfg.get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    output_dir = cfg.get("output_dir", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting training: {epochs} epochs, {len(train_loader)} batches/epoch, "
          f"grad_accum={grad_accum_steps}")
    print(f"Effective steps/epoch: {steps_per_epoch}, total_steps: {total_steps}")
    print(f"AMP: {use_amp}, Warmup: {warmup} iters")
    print(f"Batch size: {bs}, Effective batch: {bs * grad_accum_steps}")

    best_miou = 0.0
    global_step = 0
    start_epoch = 0
    optimizer.zero_grad(set_to_none=True)

    # ---- Resume ----
    resume_path = cfg.get("resume", None)
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_miou = ckpt.get("best_miou", 0.0)
        if ema is not None and "ema" in ckpt:
            ema.module.load_state_dict(ckpt["ema"])
            print("Resumed EMA shadow weights from checkpoint")
        # Fast-forward the scheduler to the resumed epoch.
        for _ in range(start_epoch * steps_per_epoch):
            scheduler.step()
        print(f"Resumed from {resume_path}, epoch {start_epoch}, best_miou {best_miou:.4f}")

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        epoch_ce = 0.0
        epoch_dice = 0.0
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            # Dual-label mode: batch = (images, noBoundary_masks, complete_masks).
            # Standard mode: batch = (images, masks).
            if len(batch) == 3:
                images, masks, complete_masks = batch
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                complete_masks = complete_masks.to(device, non_blocking=True)
            else:
                images, masks = batch
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                complete_masks = None

            with torch.amp.autocast("cuda", enabled=use_amp):
                output = model(images)
                logits = output
                if isinstance(logits, dict):
                    logits = logits["logits"]

                if loss_type == "soft_ce_plus_bdice_v2":
                    loss, bdice_v2_diag = bdice_v2_loss_fn(
                        logits=logits,
                        targets_ce=masks,
                        global_step=global_step,
                        gt_complete=complete_masks,
                    )
                    l_ce = torch.tensor(bdice_v2_diag.get("l_softce_full", 0.0))
                    l_dice = torch.tensor(bdice_v2_diag.get("l_dice_full", 0.0))
                else:
                    l_ce = ce_loss_fn(logits, masks)
                    l_dice = dice_loss_fn(logits, masks)
                    loss = l_ce + dice_weight * l_dice

                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                if grad_clip_norm is not None:
                    total_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=grad_clip_norm)
                else:
                    total_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=float('inf'))
                if batch_idx % 50 == 0:
                    print(f"  [grad_norm: {total_norm:.4f}]")
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if ema is not None:
                    ema.update(model)

            epoch_loss += loss.item() * grad_accum_steps
            epoch_ce += l_ce.item()
            epoch_dice += l_dice.item()

            if batch_idx % 50 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item() * grad_accum_steps:.4f} "
                      f"(CE: {l_ce.item():.4f} Dice: {l_dice.item():.4f}) "
                      f"LR: {lr_now:.6f}")
                if loss_type == "soft_ce_plus_bdice_v2":
                    print(f"  BDICE: T={bdice_v2_diag['boundary_weight_type']} "
                          f"lambda={bdice_v2_diag['lambda_t']:.3f} "
                          f"Lb={bdice_v2_diag['l_boundary']:.4f} "
                          f"nb={bdice_v2_diag['n_band']}")

        dt = time.time() - t0
        avg_loss = epoch_loss / len(train_loader)

        # ---- Validation ----
        # Validate every `val_every` epochs (the last epoch always validates).
        do_val = ((epoch + 1) % val_every == 0) or ((epoch + 1) == epochs)
        miou = None
        if do_val:
            eval_model = ema.module if ema is not None and global_step >= ema_start_step else model
            eval_model.eval()
            confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = eval_model(images)
                        if isinstance(logits, dict):
                            logits = logits["logits"]
                    preds = logits.argmax(dim=1).cpu().numpy()
                    targets = masks.numpy()
                    confusion += compute_confusion(preds, targets, num_classes)

            iou_per_class = []
            for c in range(num_classes):
                tp = confusion[c, c]
                fp = confusion[:, c].sum() - tp
                fn = confusion[c, :].sum() - tp
                if tp + fp + fn > 0:
                    iou_per_class.append(tp / (tp + fp + fn))
                else:
                    iou_per_class.append(0.0)
            miou = np.mean(iou_per_class)

        if miou is not None:
            print(f"\nEpoch [{epoch+1}/{epochs}] ({dt:.0f}s) Loss: {avg_loss:.4f} | "
                  f"Val mIoU: {miou:.4f}")
            for i, iou in enumerate(iou_per_class):
                name = dataset_cls.CLASS_NAMES[i] if i < len(dataset_cls.CLASS_NAMES) else f"Class{i}"
                print(f"  {name}: {iou:.4f}")
        else:
            print(f"\nEpoch [{epoch+1}/{epochs}] ({dt:.0f}s) Loss: {avg_loss:.4f} | "
                  f"Val skipped (every-{val_every} schedule)")

        if miou is not None:
            writer.add_scalar("val/mIoU", miou, epoch)
        writer.add_scalar("train/loss", avg_loss, epoch)

        # Best checkpoint (not updated before best_save_min_epoch, so the
        # EMA shadow has time to warm up).
        if miou is not None and miou > best_miou and (epoch + 1) >= best_save_min_epoch:
            best_miou = miou
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_miou": best_miou,
            }
            if ema is not None:
                ckpt["ema"] = ema.module.state_dict()
            torch.save(ckpt, os.path.join(output_dir, "best_model.pth"))
            print(f"  ** New best mIoU: {best_miou:.4f}")

        ckpt_latest = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_miou": best_miou,
        }
        if ema is not None:
            ckpt_latest["ema"] = ema.module.state_dict()
        torch.save(ckpt_latest, os.path.join(output_dir, "latest_model.pth"))

    print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if cfg.get('eval_only', False):
        raise RuntimeError(
            "Config has eval_only=true. Use an evaluation entry point instead."
        )
    train(cfg)
