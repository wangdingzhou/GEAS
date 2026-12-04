#!/usr/bin/env python3
"""Potsdam: Sliding Window + TTA Evaluation.

Usage:
    python eval_potsdam.py --checkpoint PATH --config PATH
"""

import sys, os, argparse, torch, numpy as np, cv2
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from model import get_model
from dataset_potsdam import PotsdamDataset
from torchvision import transforms
from omegaconf import OmegaConf

CLASS_NAMES = PotsdamDataset.CLASS_NAMES
NUM_CLASSES = PotsdamDataset.NUM_CLASSES
IGNORE_IDX = -1  # No ignore — all 6 classes participate
CLUTTER_IDX = 5  # Clutter is the 6th class in Potsdam's 6-class mapping
                  # (["Impervious", "Building", "LowVeg", "Tree", "Car", "Clutter"])
                  # Excluded from mIoU-5 / mF1-5 per the evaluation protocol.
FINAL_EVAL_STRIDE = 256
FINAL_EVAL_SCALES = "0.75,1.0,1.25,1.5"

_NORM_MAP = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "sat493m": ([0.430, 0.411, 0.296], [0.213, 0.156, 0.143]),
}


def _inference_tile(model, tile, device):
    """Run one tile through the model and return the class logits."""
    out = model(tile)
    if isinstance(out, dict):
        return out["logits"]
    return out


# Default policy: prefer EMA weights when present (standard segmentation practice).
# Caller can override with prefer_ema=False to eval raw model state instead.
def load_model(checkpoint_path, config_path, device, prefer_ema=True):
    cfg = OmegaConf.load(config_path)
    cfg = OmegaConf.to_container(cfg, resolve=True)
    model = get_model(cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    loaded_from = "unknown"
    if isinstance(ckpt, dict):
        if prefer_ema and "ema" in ckpt:
            state = ckpt["ema"]
            loaded_from = "ema"
        elif "model" in ckpt:
            state = ckpt["model"]
            loaded_from = "model"
        else:
            state = ckpt
            loaded_from = "raw"
    else:
        state = ckpt
        loaded_from = "raw"
    print(f"Loaded weights from checkpoint[{loaded_from}] (prefer_ema={prefer_ema})")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        # _variant_out_conv aliases _decoder.out_conv; checkpoints may or may
        # not carry the alias key, so strict=False is used here.
        print(f"[load] strict=False missing={len(missing)} unexpected={len(unexpected)}")
    model = model.to(device)
    model.eval()
    return model


def sliding_window_inference(model, image_tensor, tile_size, stride, device, fusion="logit"):
    C, H, W = image_tensor.shape
    if H <= tile_size and W <= tile_size:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
            tile = image_tensor.unsqueeze(0).to(device)
            logits = _inference_tile(model, tile, device)
        return logits.squeeze(0).cpu().float()

    logits_sum = torch.zeros(NUM_CLASSES, H, W)
    count_map = torch.zeros(1, H, W)

    pad_h = max(0, tile_size - H)
    pad_w = max(0, tile_size - W)
    if pad_h > 0 or pad_w > 0:
        image_tensor = F.pad(image_tensor, (0, pad_w, 0, pad_h), mode="reflect")
        _, pH, pW = image_tensor.shape
    else:
        pH, pW = H, W

    ys = list(range(0, pH - tile_size + 1, stride))
    xs = list(range(0, pW - tile_size + 1, stride))
    if not ys or ys[-1] + tile_size < pH:
        ys.append(pH - tile_size)
    if not xs or xs[-1] + tile_size < pW:
        xs.append(pW - tile_size)

    for y in ys:
        for x in xs:
            crop = image_tensor[:, y:y+tile_size, x:x+tile_size]
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
                crop_logits = _inference_tile(model, crop.unsqueeze(0).to(device), device)
            crop_logits = crop_logits.float().cpu()

            y_end = min(y + tile_size, H)
            x_end = min(x + tile_size, W)
            ch, cw = y_end - y, x_end - x
            # Crop (not interpolate) the valid region; reflect-padded rows/cols
            # at the bottom/right of the last tile must be discarded, not squashed
            # back into the valid area.
            if fusion == "vote":
                # Hard majority over overlapping tiles: one argmax vote per
                # pixel per tile; ties resolve to the lower class index.
                oh = F.one_hot(crop_logits[0, :, :ch, :cw].argmax(dim=0), NUM_CLASSES)
                logits_sum[:, y:y_end, x:x_end] += oh.permute(2, 0, 1).float()
            else:
                logits_sum[:, y:y_end, x:x_end] += crop_logits[0, :, :ch, :cw]
            count_map[:, y:y_end, x:x_end] += 1

    return logits_sum / count_map.clamp(min=1)


def inference_with_tta(model, image_tensor, tile_size, stride, device, tta_mode, fusion="logit"):
    logits = sliding_window_inference(model, image_tensor, tile_size, stride, device, fusion=fusion)
    count = 1

    if "hflip" in tta_mode:
        flipped = torch.flip(image_tensor, [-1])
        logits_flip = sliding_window_inference(model, flipped, tile_size, stride, device, fusion=fusion)
        logits += torch.flip(logits_flip, [-1])
        count += 1

    if "vflip" in tta_mode:
        flipped = torch.flip(image_tensor, [-2])
        logits_flip = sliding_window_inference(model, flipped, tile_size, stride, device, fusion=fusion)
        logits += torch.flip(logits_flip, [-2])
        count += 1

    return logits / count


def compute_confusion(pred, target, num_classes, ignore_idx=255):
    valid = (target >= 0) & (target < num_classes) & (target != ignore_idx)
    p = pred[valid].astype(np.int32)
    t = target[valid].astype(np.int32)
    idx = t * num_classes + p
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def inference_with_mst(model, image_tensor, tile_size, stride, device, scales, tta_mode, fusion="logit"):
    """Multi-Scale Testing: run inference at multiple scales, average logits."""
    C, H, W = image_tensor.shape
    logits_sum = None

    for si, scale in enumerate(scales):
        print(f"    [scale {si+1}/{len(scales)}] {scale:.2f}x")
        if scale != 1.0:
            new_H, new_W = int(H * scale), int(W * scale)
            scaled = F.interpolate(
                image_tensor.unsqueeze(0), size=(new_H, new_W),
                mode="bilinear", align_corners=False
            ).squeeze(0)
        else:
            scaled = image_tensor

        if tta_mode:
            logits = inference_with_tta(model, scaled, tile_size, stride, device, tta_mode, fusion=fusion)
        else:
            logits = sliding_window_inference(model, scaled, tile_size, stride, device, fusion=fusion)

        if logits.shape[1:] != (H, W):
            logits = F.interpolate(
                logits.unsqueeze(0), size=(H, W),
                mode="bilinear", align_corners=False
            ).squeeze(0)

        if logits_sum is None:
            logits_sum = logits
        else:
            logits_sum += logits

    return logits_sum / len(scales)


def evaluate(model, data_root, tile_size, stride, device, tta_mode, scales=None, input_norm="imagenet", split_preset="adv_ms_eg", use_noBoundary_labels=False, fusion="logit", out_dir=None):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    val_ds = PotsdamDataset(root=data_root, split="val", transform=False,
                            image_size=6000, split_preset=split_preset,
                            use_noBoundary_labels=use_noBoundary_labels,
                            cache=False)
    mean, std = _NORM_MAP.get(input_norm, _NORM_MAP["imagenet"])
    normalize = transforms.Normalize(mean=mean, std=std)
    scale_str = f", scales={[f'{s:.2f}' for s in scales]}" if scales else ""
    print(f"Eval: {len(val_ds)} tiles, tile={tile_size}, stride={stride}, tta={tta_mode}{scale_str}, norm={input_norm}")

    for i in range(len(val_ds)):
        img_path = val_ds.images[i]
        mask_path = val_ds.masks[i]

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask_bgr = cv2.imread(mask_path)
        mask = val_ds._color_to_label(mask_bgr)
        H, W = image.shape[:2]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = normalize(image_tensor)

        if scales and len(scales) > 1:
            logits = inference_with_mst(model, image_tensor, tile_size, stride, device, scales, tta_mode, fusion=fusion)
        elif tta_mode:
            logits = inference_with_tta(model, image_tensor, tile_size, stride, device, tta_mode, fusion=fusion)
        else:
            logits = sliding_window_inference(model, image_tensor, tile_size, stride, device, fusion=fusion)

        if logits.shape[1:] != (H, W):
            logits = F.interpolate(logits.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)

        pred = logits.argmax(dim=0).numpy()
        confusion += compute_confusion(pred, mask, NUM_CLASSES, IGNORE_IDX)

        print(f"  [{i+1}/{len(val_ds)}] tile {os.path.basename(img_path)}")

    # IoU per class
    ious = []
    for cls in range(NUM_CLASSES):
        tp = confusion[cls, cls]
        union = confusion[cls].sum() + confusion[:, cls].sum() - tp
        ious.append(tp / union if union > 0 else 0.0)

    # F1 per class
    f1s = []
    for cls in range(NUM_CLASSES):
        tp = confusion[cls, cls]
        precision = tp / confusion[:, cls].sum() if confusion[:, cls].sum() > 0 else 0
        recall = tp / confusion[cls, :].sum() if confusion[cls, :].sum() > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1s.append(float(f1))

    # OA
    total = confusion.sum()
    oa = float(confusion.diagonal().sum() / total) if total > 0 else 0.0

    miou_value = float(np.mean(ious))

    # Dump raw confusion matrix as CSV (rows=GT, cols=Pred).
    import csv as _csv
    _cm_dir = out_dir if out_dir is not None else os.path.join(
        os.path.dirname(__file__), "..", "outputs", "eval")
    _cm_path = os.path.join(_cm_dir, "confusion_matrix.csv")
    try:
        os.makedirs(os.path.dirname(_cm_path), exist_ok=True)
        with open(_cm_path, "w", newline="") as _fh:
            _w = _csv.writer(_fh)
            _w.writerow(["gt\\pred"] + [PotsdamDataset.CLASS_NAMES[i] for i in range(NUM_CLASSES)] + ["row_total"])
            for _r in range(NUM_CLASSES):
                _w.writerow([PotsdamDataset.CLASS_NAMES[_r]] + [int(confusion[_r, _c]) for _c in range(NUM_CLASSES)] + [int(confusion[_r].sum())])
            _w.writerow(["col_total"] + [int(confusion[:, _c].sum()) for _c in range(NUM_CLASSES)] + [int(total)])
        print(f"[confusion_matrix] saved to {_cm_path}")
    except Exception as _e:
        print(f"[confusion_matrix] save failed: {_e}")

    # Sanity check: the 6-class metric including Clutter must be present
    # (Clutter index = CLUTTER_IDX = 5, see constant near top of file).
    assert len(ious) == NUM_CLASSES, f"Expected {NUM_CLASSES} IoUs (incl Clutter), got {len(ious)}"

    # Build the result dict.
    # 5-class = exclude Clutter (index CLUTTER_IDX). Use ious[:CLUTTER_IDX] +
    # ious[CLUTTER_IDX+1:] form so this generalizes if CLUTTER_IDX moves.
    ious_5 = ious[:CLUTTER_IDX] + ious[CLUTTER_IDX + 1:]
    f1s_5 = f1s[:CLUTTER_IDX] + f1s[CLUTTER_IDX + 1:]
    r = {
        "miou_5_class": float(np.mean(ious_5)),
        "miou_6_class": float(np.mean(ious)),
        "mf1_5_class": float(np.mean(f1s_5)),
        "mf1_6_class": float(np.mean(f1s)),
        "oa": float(oa),
        "per_class_iou": [float(x) for x in ious],
        "per_class_f1": [float(x) for x in f1s],
    }

    # Consistency check.
    assert abs(np.mean(ious) - r["miou_6_class"]) < 1e-6
    assert abs(np.mean(ious_5) - r["miou_5_class"]) < 1e-6
    assert abs(np.mean(f1s) - r["mf1_6_class"]) < 1e-6
    assert abs(np.mean(f1s_5) - r["mf1_5_class"]) < 1e-6

    print(f"[metric_check] 6-class mIoU verified: {r['miou_6_class']:.6f}")
    print(f"[metric_check] 5-class mIoU verified: {r['miou_5_class']:.6f}")
    print(f"[metric_check] per-class IoU: {[f'{i:.4f}' for i in r['per_class_iou']]}")
    print(f"[metric_check] per-class F1:  {[f'{i:.4f}' for i in r['per_class_f1']]}")

    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=FINAL_EVAL_STRIDE)
    parser.add_argument("--tta", default="hflip+vflip", choices=["hflip", "vflip", "hflip+vflip", "none"])
    parser.add_argument(
        "--scales",
        default=FINAL_EVAL_SCALES,
        help="Multi-scale testing, e.g. 0.75,1.0,1.25; use 'none' to disable",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--fusion", default="logit", choices=["logit", "vote"],
                        help="Overlapping-tile aggregation: logit-average (default) or hard majority vote")
    parser.add_argument("--prefer_ema", type=str, default="true",
                        choices=["true", "false"],
                        help="If 'true' (default), eval ckpt['ema']; if 'false', eval ckpt['model'].")
    parser.add_argument("--out_dir", default=None,
                        help="If set, metrics.json saved here (parity with eval_loveda.py / eval_vaihingen.py).")
    args = parser.parse_args()

    cfg_for_path = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if args.data_root is None:
        args.data_root = cfg_for_path.get("data_root", "./datasets/ISPRS_Potsdam")

    if args.tta == "none":
        args.tta = ""

    scales = None
    if args.scales and args.scales.lower() != "none":
        scales = [float(s) for s in args.scales.split(",")]
        print(f"MST scales: {scales}")

    device = torch.device("cuda")
    print(f"Tile={args.tile_size}, Stride={args.stride}, TTA={args.tta or 'none'}")

    model = load_model(args.checkpoint, args.config, device, prefer_ema=(args.prefer_ema == "true"))
    print("Model loaded")

    cfg_dict = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    input_norm = cfg_dict.get("input_norm", "imagenet")
    split_preset = cfg_dict.get("split_preset", "adv_ms_eg")
    use_noBoundary_labels = bool(cfg_dict.get("use_noBoundary_labels", False))
    print(f"Using split_preset={split_preset}, use_noBoundary_labels={use_noBoundary_labels}")

    r = evaluate(
        model, args.data_root, args.tile_size, args.stride, device, args.tta, scales,
        input_norm, split_preset, use_noBoundary_labels,
        fusion=args.fusion, out_dir=args.out_dir,
    )

    # Attach evaluation metadata.
    r["split_preset"] = split_preset
    r["checkpoint"] = os.path.basename(args.checkpoint)
    r["prefer_ema"] = (args.prefer_ema == "true")

    tags = ["Sliding Window"]
    if args.tta:
        tags.append(f"TTA({args.tta})")
    if scales:
        tags.append(f"MST({args.scales})")
    tag_str = " + ".join(tags)

    # Human-readable block.
    print(f"\n{tag_str}")
    print(f"  mIoU-5 (excl Clutter): {r['miou_5_class']:.2%}")
    print(f"  mIoU-6 (incl Clutter): {r['miou_6_class']:.2%}")
    print(f"  mF1-5  (excl Clutter): {r['mf1_5_class']:.2%}")
    print(f"  mF1-6  (incl Clutter): {r['mf1_6_class']:.2%}")
    print(f"  OA:                    {r['oa']:.2%}")
    print(f"  {'Class':<15} {'IoU':>8} {'F1':>8}")
    print(f"  {'-'*35}")
    for name, iou, f1 in zip(CLASS_NAMES, r["per_class_iou"], r["per_class_f1"]):
        print(f"  {name:<15} {iou:>8.2%} {f1:>8.2%}")

    # Machine-readable JSON to stdout (single line, easy to grep / redirect).
    import json
    print(f"\n[metrics_json] {json.dumps(r)}")

    if args.out_dir is not None:
        os.makedirs(args.out_dir, exist_ok=True)
        metrics_path = os.path.join(args.out_dir, "metrics.json")
        with open(metrics_path, "w") as fh:
            json.dump(r, fh, indent=2)
        print(f"[metrics] saved to {metrics_path}")


if __name__ == "__main__":
    main()
