"""Evaluation for iSAID (GEAS).

EVAL GEOMETRY IS INDEPENDENT OF THE TRAINING CROP: whatever crop a checkpoint was
trained at, it is evaluated on the original 896x896 val patches with the
512x512 / stride-256 sliding window (offsets {0, 256, 384} per axis = 9 windows),
the same window used on Potsdam/Vaihingen/LoveDA. Nothing in the run reads the
crop: the loop below reads the raw patch files rather than
ISAIDDataset.__getitem__ (whose non-train path would resize them), and the val
dataset object is pinned to image_size=896 because it only supplies file names
and normalization constants. <tile>/<stride> are recorded in metrics.json
together with the protocol string.

Protocol:
  - All 16 classes (incl. background) enter mIoU/mF1; reduce_zero_label=False.
  - Reported setting: no-TTA single-scale (--tta none --scales none), EMA weights.
  - Uniform logit fusion across the 9 windows.
  - Pooled confusion across all val patches; ignore = 255 (converter padding).

The inference and confusion primitives are imported from eval_potsdam;
this module adds the iSAID dataset plumbing and the metric keys.

Usage:
  python eval_isaid.py --checkpoint CKPT --config CFG --tile_size 512 --stride 256 \
      [--tta none --scales none] [--out_dir DIR]
"""

import argparse
import json
import os
import sys

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_potsdam as ep  # primitives: model build, loaders, confusion
from dataset_isaid import ISAIDDataset


def sliding_window_inference_nc(model, image_tensor, tile_size, stride, device, fusion="logit"):
    """Class-agnostic sliding window.

    ep.sliding_window_inference allocates its accumulator from the module-global
    NUM_CLASSES=6 — fine for the 6-class entries, wrong for 16-class iSAID when
    the multi-window path is taken (--tile_size < patch, MST scales > 1.0, or
    future whole-image inference). Its single-window early-return (H,W <= tile)
    returns raw model logits and is class-agnostic, so we delegate to it there;
    the multi-window path below mirrors it but takes C from the model output.
    """
    C, H, W = image_tensor.shape
    if H <= tile_size and W <= tile_size:
        return ep.sliding_window_inference(model, image_tensor, tile_size, stride,
                                           device, fusion=fusion)

    logits_sum = None
    count_map = torch.zeros(1, H, W)
    pad_h = max(0, tile_size - H)
    pad_w = max(0, tile_size - W)
    if pad_h > 0 or pad_w > 0:
        image_tensor = F.pad(image_tensor, (0, pad_w, 0, pad_h), mode="reflect")
    _, pH, pW = image_tensor.shape
    ys = list(range(0, pH - tile_size + 1, stride))
    xs = list(range(0, pW - tile_size + 1, stride))
    if not ys or ys[-1] + tile_size < pH:
        ys.append(pH - tile_size)
    if not xs or xs[-1] + tile_size < pW:
        xs.append(pW - tile_size)
    for y in ys:
        for x in xs:
            crop = image_tensor[:, y:y + tile_size, x:x + tile_size]
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
                crop_logits = ep._inference_tile(model, crop.unsqueeze(0).to(device), device)
            crop_logits = crop_logits.float().cpu()
            if logits_sum is None:
                logits_sum = torch.zeros(crop_logits.shape[1], H, W)
            y_end, x_end = min(y + tile_size, H), min(x + tile_size, W)
            ch, cw = y_end - y, x_end - x
            if fusion == "vote":
                oh = F.one_hot(crop_logits[0, :, :ch, :cw].argmax(dim=0),
                               crop_logits.shape[1])
                logits_sum[:, y:y_end, x:x_end] += oh.permute(2, 0, 1).float()
            else:
                logits_sum[:, y:y_end, x:x_end] += crop_logits[0, :, :ch, :cw]
            count_map[:, y:y_end, x:x_end] += 1
    return logits_sum / count_map.clamp(min=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile_size", type=int, default=512,
                        help="Evaluation window is 512 (same as P/V/L); an 896"
                             "default would evaluate a different protocol.")
    parser.add_argument("--stride", type=int, default=256,
                        help="Stride is 256: a 512 window on a 896 patch is"
                             " 9 windows (offsets 0/256/384 per axis).")
    parser.add_argument("--tta", default="none", choices=["hflip", "vflip", "hflip+vflip", "none"])
    parser.add_argument("--scales", default="none",
                        help="Multi-scale testing, e.g. 0.75,1.0,1.25; 'none' = protocol primary.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--fusion", default="logit", choices=["logit", "vote"])
    parser.add_argument("--prefer_ema", type=str, default="true", choices=["true", "false"])
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--max_patches", type=int, default=0,
                        help="Debug option: evaluate only the first N val patches (0 = all).")
    args = parser.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if args.data_root is None:
        args.data_root = cfg.get("data_root", "./datasets/iSAID")

    num_classes = ISAIDDataset.NUM_CLASSES
    assert int(cfg.get("num_classes", 16)) == num_classes, \
        f"config num_classes {cfg.get('num_classes')} != ISAIDDataset.NUM_CLASSES {num_classes}"
    # eval_potsdam's sliding-window accumulator and its TTA/MST wrappers size
    # themselves from the module global NUM_CLASSES (=6 there). Rebinding it here
    # is what makes ep.inference_with_tta / ep.inference_with_mst correct for
    # 16-class iSAID whenever the multi-window path is taken.
    ep.NUM_CLASSES = num_classes

    # Fixed 896, NOT cfg.image_size: this dataset object only supplies the val file
    # list, the L-mode label paths and the normalization constants. Pinning it to the
    # native patch size keeps the startup log ("patches of N") consistent for
    # crop-512 configs; eval geometry comes from --tile_size/--stride below.
    val_ds = ISAIDDataset(root=args.data_root, split="val", transform=False,
                          image_size=896,
                          input_norm=cfg.get("input_norm", "imagenet"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ep.load_model(args.checkpoint, args.config, device,
                          prefer_ema=args.prefer_ema == "true")
    model = model.to(device).eval()

    scales = None if args.scales == "none" else [float(s) for s in args.scales.split(",")]
    tta_mode = None if args.tta == "none" else args.tta

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    n_eval = args.max_patches if args.max_patches > 0 else len(val_ds)
    with torch.no_grad():
        for i in range(n_eval):
            image = cv2.imread(val_ds.images[i], cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask = np.array(Image.open(val_ds.masks[i]))

            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            image_tensor = val_ds.normalize(image_tensor)

            if scales and len(scales) > 1:
                logits = ep.inference_with_mst(model, image_tensor, args.tile_size,
                                               args.stride, device, scales, tta_mode,
                                               fusion=args.fusion)
            elif tta_mode:
                logits = ep.inference_with_tta(model, image_tensor, args.tile_size,
                                               args.stride, device, tta_mode,
                                               fusion=args.fusion)
            else:
                logits = sliding_window_inference_nc(model, image_tensor, args.tile_size,
                                                     args.stride, device, fusion=args.fusion)
            if logits.shape[1:] != mask.shape[:2]:
                logits = F.interpolate(logits.unsqueeze(0), size=mask.shape[:2],
                                       mode="bilinear", align_corners=False).squeeze(0)
            pred = logits.argmax(dim=0).numpy()
            confusion += ep.compute_confusion(pred, mask, num_classes, ISAIDDataset.IGNORE_INDEX)
            if (i + 1) % 500 == 0 or i + 1 == n_eval:
                print(f"  [{i+1}/{n_eval}] patches done", flush=True)

    ious = []
    f1s = []
    absent = []
    for cls in range(num_classes):
        tp = confusion[cls, cls]
        union = confusion[cls].sum() + confusion[:, cls].sum() - tp
        if union == 0:
            # Class absent from GT and never predicted: nan, NOT 0.0 — a 0.0 here
            # would silently deflate mIoU by absent/16.
            absent.append(cls)
            ious.append(float("nan"))
            f1s.append(float("nan"))
            continue
        ious.append(tp / union)
        precision = tp / confusion[:, cls].sum() if confusion[:, cls].sum() > 0 else 0
        recall = tp / confusion[cls, :].sum() if confusion[cls, :].sum() > 0 else 0
        f1s.append(2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0)
    if absent:
        raise AssertionError(
            f"classes {[ISAIDDataset.CLASS_NAMES[c] for c in absent]} have zero "
            "union in the val split; the 16-class mean is undefined — fix the "
            "class mapping rather than averaging over a phantom class.")
    total = confusion.sum()
    if scales and len(scales) > 1:
        inference_protocol = f"MST scales {args.scales}, TTA {args.tta}"
    elif tta_mode:
        inference_protocol = f"single-scale, TTA {args.tta}"
    else:
        inference_protocol = "no-TTA single-scale"
    r = {
        "miou_16_class": float(np.mean(ious)),
        "mf1_16_class": float(np.mean(f1s)),
        # Background-excluded variant for comparison with works that drop
        # background (background is ~97% of iSAID pixels, so the two conventions
        # differ by ~2 points). The primary metric is the 16-class mean.
        "miou_15_class_nobg": float(np.mean(ious[1:])),
        "mf1_15_class_nobg": float(np.mean(f1s[1:])),
        "oa": float(confusion.diagonal().sum() / total) if total > 0 else 0.0,
        "per_class_iou": [float(x) for x in ious],
        "per_class_f1": [float(x) for x in f1s],
        "class_names": list(ISAIDDataset.CLASS_NAMES),
        "n_val_patches": n_eval,
        "tile_size": int(args.tile_size),
        "stride": int(args.stride),
        "tta": args.tta,
        "scales": args.scales,
        "fusion": args.fusion,
        "protocol": (f"{inference_protocol}, {int(args.tile_size)}x{int(args.tile_size)}"
                     f"/stride-{int(args.stride)} sliding window on the original 896"
                     " patches, 16-class incl background, pooled confusion"),
    }

    print(f"mIoU-16: {r['miou_16_class']:.2%}  mF1-16: {r['mf1_16_class']:.2%}  OA: {r['oa']:.2%}  "
          f"| nobg: mIoU-15 {r['miou_15_class_nobg']:.2%}")
    for name, iou in zip(ISAIDDataset.CLASS_NAMES, r["per_class_iou"]):
        print(f"  {name:>22s}  {iou:.4f}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
            json.dump(r, f, indent=2)
        np.save(os.path.join(args.out_dir, "confusion.npy"), confusion)
        print(f"[eval_isaid] metrics saved to {args.out_dir}")


if __name__ == "__main__":
    main()
