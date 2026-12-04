"""iSAID semantic segmentation dataset (mmseg-converted patches) for GEAS.

Storage: 896x896 patches, the mmseg converter's fixed grid. The training crop is
a config knob, not a storage property (configs pass image_size, e.g. 512), see
item 4 below.
    root/
    ├── img_dir/{train,val,test}/P0000_0_896_0_896.png                    (RGB 896x896)
    └── ann_dir/{train,val,test}/P0000_0_896_0_896_instance_color_RGB.png (L-mode, 16-class ids;
                                                                          the _instance_color_RGB suffix is the
                                                                          official converter's label naming)

Classes (16, in the mmseg iSAIDDataset.METAINFO order):
    0=background, 1=ship, 2=store_tank, 3=baseball_diamond, 4=tennis_court,
    5=basketball_court, 6=Ground_Track_Field, 7=Bridge, 8=Large_Vehicle,
    9=Small_Vehicle, 10=Helicopter, 11=Swimming_pool, 12=Roundabout,
    13=Soccer_ball_field, 14=plane, 15=Harbor

Design notes:
  1. No full in-RAM cache: ~24k train patches at 896x896x3 would not fit on a
     typical training host, so patches are read per item.
  2. Official split = directory split (train/val); no split_preset machinery.
  3. Labels are single-channel id PNGs (L-mode) — loaded via PIL as raw class
     indices; no color decoding. (A P-mode converter setting remaps indices,
     so the converter writes L-mode.)
  4. Augmentation = the shared geometric recipe (resize_scale 0.5-2.0 -> crop
     image_size with zero/ignore padding when smaller -> hflip/vflip -> k*90
     rotation). image_size is the training crop (e.g. 512), not the patch size:
     scale jitter is applied to the whole 896
     patch and the crop is then taken out of it. The non-train path resizes to
     image_size instead, so train_cross passes val_image_size (896) for the val
     split and eval_isaid.py pins it to 896 as well, so no path compares
     against a patch downsampled to the crop. PMD stays off by default.
     There is no dual-label / noBoundary mode for iSAID.
  5. Ignore index 255 (converter pads label patches with 255 at borders).
"""

import os
import random

import cv2
# Single-threaded cv2 and torch inside DataLoader workers: with N workers the
# default per-op thread pools multiply and collapse throughput. No numerical
# effect.
cv2.setNumThreads(0)

import numpy as np
import torch
torch.set_num_threads(1)

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ISAIDDataset(Dataset):
    """iSAID 896-patch dataset, 16 classes, official train/val directory split."""

    CLASS_NAMES = [
        "background", "ship", "store_tank", "baseball_diamond",
        "tennis_court", "basketball_court", "Ground_Track_Field", "Bridge",
        "Large_Vehicle", "Small_Vehicle", "Helicopter", "Swimming_pool",
        "Roundabout", "Soccer_ball_field", "plane", "Harbor",
    ]
    NUM_CLASSES = 16
    IGNORE_INDEX = 255

    _NORM_MAP = {
        "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        # Sat-493M DINOv3 statistics, identical to src/dataset.py so that the
        # MM-DINO / SatDINO-family models keep their official normalization.
        "sat493m": ([0.430, 0.411, 0.296], [0.213, 0.156, 0.143]),
    }

    def __init__(self, root: str, split: str = "train", transform: bool = True,
                 image_size: int = 896, input_norm: str = "imagenet",
                 hflip: bool = True, vflip: bool = True, rotation: bool = True,
                 resize_scale: tuple = (0.5, 2.0),
                 photo_metric: bool = False, pmd_brightness: int = 24,
                 pmd_contrast: tuple = (0.65, 1.35), pmd_saturation: tuple = (0.65, 1.35),
                 pmd_hue: int = 0, cat_max_ratio: float | None = None,
                 scale_first: bool = False, samples_per_tile: int = 1,
                 **_ignored):
        """Extra kwargs (samples_per_tile, split_preset, dual_label, ...) are
        accepted and ignored so GEAS configs can carry uniform keys across
        datasets without a dispatch rewrite."""
        if split not in ("train", "val"):
            raise ValueError(f"iSAID split must be train or val, got {split}")
        self.root = root
        self.split = split
        self.transform = transform and split == "train"
        self.image_size = image_size
        self.hflip = hflip
        self.vflip = vflip
        self.rotation = rotation
        self.resize_scale = tuple(resize_scale)
        self.pmd = None
        if photo_metric:
            from transforms import PhotoMetricDistortion
            self.pmd = PhotoMetricDistortion(
                brightness_delta=pmd_brightness, contrast_range=pmd_contrast,
                saturation_range=pmd_saturation, hue_delta=pmd_hue)
            print(f"[recipe:isaid] PMD(b={pmd_brightness},c={pmd_contrast},"
                  f"s={pmd_saturation},hue={pmd_hue}) cat_max={cat_max_ratio} "
                  f"scale_first={scale_first}")
        if input_norm not in self._NORM_MAP:
            raise ValueError(f"Unknown input_norm={input_norm}. Choose from {list(self._NORM_MAP)}")
        self.input_norm = input_norm
        mean, std = self._NORM_MAP[input_norm]
        self.normalize = transforms.Normalize(mean=mean, std=std)

        img_dir = os.path.join(root, "img_dir", split)
        ann_dir = os.path.join(root, "ann_dir", split)
        if not os.path.isdir(img_dir) or not os.path.isdir(ann_dir):
            raise FileNotFoundError(
                f"iSAID_mmseg layout not found under {root} "
                f"(need img_dir/{split} + ann_dir/{split}; run the mmseg converter first)")
        self.images = sorted(
            os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".png"))
        # Official converter label naming: <stem>_instance_color_RGB.png
        # (image basename does NOT match label basename).
        self.masks = [
            os.path.join(ann_dir, os.path.splitext(os.path.basename(p))[0] + "_instance_color_RGB.png")
            for p in self.images
        ]
        missing = [m for m in self.masks if not os.path.exists(m)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} label patches missing, e.g. {missing[:3]}")
        # Unsupported options raise an error rather than being ignored.
        # iSAID patches are read per item with no retry loop, so cat_max_ratio has
        # nothing to sample-reject; scale_first is Potsdam-tile-specific.
        if cat_max_ratio is not None:
            raise NotImplementedError(
                "cat_max_ratio is not implemented in ISAIDDataset (no per-tile "
                "rejection); remove the key from the iSAID config instead of "
                "silently disabling it.")
        if scale_first:
            raise NotImplementedError(
                "scale_first is not implemented in ISAIDDataset (patches, not "
                "large tiles); remove the key from the iSAID config.")

        # Class-id contract check: 2-D index masks with values in 0..15 plus the
        # converter's 255 border padding. This catches shape, colour-label and
        # out-of-range errors.
        sample_idx = sorted({0, len(self.masks) // 2, len(self.masks) - 1})
        for i in sample_idx:
            arr = np.array(Image.open(self.masks[i]))
            if arr.ndim != 2:
                raise ValueError(
                    f"{self.masks[i]} is not a 2-D id-PNG (shape {arr.shape}); "
                    "the converter saved colour labels instead of class ids.")
            bad = np.setdiff1d(
                np.unique(arr),
                np.append(np.arange(self.NUM_CLASSES), self.IGNORE_INDEX))
            if bad.size:
                raise ValueError(
                    f"{self.masks[i]} has out-of-contract label values {bad[:5].tolist()}; "
                    f"expected 0..{self.NUM_CLASSES - 1} or 255.")

        self._rng = None  # per-worker deterministic RNG, see _get_rng
        print(f"iSAID {split}: {len(self.images)} patches of {self.image_size} "
              f"(official directory split; label ids 0..{self.NUM_CLASSES-1}+255 verified)")

    def __len__(self):
        return len(self.images)

    def _pad_to(self, arr: np.ndarray, size: int, value: int, is_label: bool):
        """Bottom/right pad (mirror of mmseg RandomCrop padding semantics)."""
        h, w = arr.shape[:2]
        if h >= size and w >= size:
            return arr
        if is_label:
            pad = np.full((max(h, size), max(w, size)), value, dtype=arr.dtype)
        else:
            pad = np.zeros((max(h, size), max(w, size), arr.shape[2]), dtype=arr.dtype)
        pad[:h, :w] = arr
        return pad

    def _get_rng(self) -> "random.Random":
        """Per-worker RNG.

        torch.initial_seed() inside a DataLoader worker = base_seed + worker_id,
        where base_seed derives from the main process's global torch RNG state.
        NOTE: worker base_seed derives from torch.initial_seed(), which
        reflects the main process's torch RNG state; seed that state in the
        training entry for a reproducible augmentation stream. Deriving from
        torch.initial_seed() is still better than a per-sample
        random.Random(), which would draw from OS entropy inside each call."""
        if self._rng is None:
            self._rng = random.Random(torch.initial_seed() % (2**31))
        return self._rng

    def _train_augment(self, image: np.ndarray, mask: np.ndarray):
        rng = self._get_rng()
        # 1) scale jitter: resize the whole patch by a factor in resize_scale
        if self.resize_scale:
            lo, hi = self.resize_scale
            factor = rng.uniform(lo, hi)
            if abs(factor - 1.0) > 1e-3:
                h, w = mask.shape[:2]
                nh, nw = int(round(h * factor)), int(round(w * factor))
                image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        # 2) random crop to image_size (pad if the jittered patch is smaller)
        size = self.image_size
        image = self._pad_to(image, size, 0, is_label=False)
        mask = self._pad_to(mask, size, self.IGNORE_INDEX, is_label=True)
        h, w = mask.shape[:2]
        y0 = rng.randint(0, h - size)
        x0 = rng.randint(0, w - size)
        image = image[y0:y0 + size, x0:x0 + size]
        mask = mask[y0:y0 + size, x0:x0 + size]
        # 3) PMD (optional, off by default)
        if self.pmd is not None:
            image = self.pmd(image)
        # 4) flips
        if self.hflip and rng.random() < 0.5:
            image = image[:, ::-1]
            mask = mask[:, ::-1]
        if self.vflip and rng.random() < 0.5:
            image = image[::-1]
            mask = mask[::-1]
        # 5) k*90 rotation
        if self.rotation:
            k = rng.randrange(4)
            if k:
                image = np.ascontiguousarray(np.rot90(image, k))
                mask = np.ascontiguousarray(np.rot90(mask, k))
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int):
        image = cv2.imread(self.images[idx], cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = np.array(Image.open(self.masks[idx]))  # L-mode PNG -> class ids

        if self.transform:
            image, mask = self._train_augment(image, mask)
        else:
            size = self.image_size
            if image.shape[0] != size or image.shape[1] != size:
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image = self.normalize(image)
        mask = torch.from_numpy(mask.astype(np.int64))
        return image, mask
