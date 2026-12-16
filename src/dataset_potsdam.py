import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class PotsdamDataset(Dataset):


    COLOR_MAP = {
        (255, 255, 255): 0,
        (255, 0,   0  ): 1,
        (255, 255, 0  ): 2,
        (0,   255, 0  ): 3,
        (0,   255, 255): 4,
        (0,   0,   255): 5,
    }

    CLASS_NAMES = ["Impervious", "Building", "LowVeg", "Tree", "Car", "Clutter"]
    NUM_CLASSES = 6
    IGNORE_INDEX = -1

    _NORM_MAP = {
        "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        "sat493m": ([0.430, 0.411, 0.296], [0.213, 0.156, 0.143]),
    }


    TRAIN_TILES = [
        "6_10", "7_10", "2_12", "3_11", "2_10", "7_8",
        "5_10", "3_12", "5_12", "7_11", "7_9", "6_9",
        "7_7", "4_12", "6_8", "6_12", "6_7", "4_11",
    ]
    VAL_TILES = [
        "4_10", "5_11", "2_11", "3_10", "6_11", "7_12",
    ]

    SPLIT_PRESETS = {
        "isprs": (TRAIN_TILES, VAL_TILES),
    }

    def __init__(self, root: str, split: str = "train", transform: bool = True,
                 image_size: int = 512, tile_ids: list = None,
                 samples_per_tile: int = 1, input_norm: str = "imagenet",
                 split_preset: str = "isprs",
                 use_noBoundary_labels: bool = False,
                 dual_label: bool = False,
                 photo_metric: bool = False, pmd_brightness: int = 24,
                 pmd_contrast: tuple = (0.65, 1.35), pmd_saturation: tuple = (0.65, 1.35),
                 pmd_hue: int = 0, cat_max_ratio: float | None = None,
                 scale_first: bool = False, cache: bool = True):
        self.root = root
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.samples_per_tile = samples_per_tile if (split == "train" and transform) else 1


        self.use_noBoundary_labels = bool(use_noBoundary_labels)

        self.cat_max_ratio = cat_max_ratio
        self.scale_first = scale_first
        self.pmd = None
        if photo_metric:
            from transforms import PhotoMetricDistortion
            self.pmd = PhotoMetricDistortion(
                brightness_delta=pmd_brightness, contrast_range=pmd_contrast,
                saturation_range=pmd_saturation, hue_delta=pmd_hue)
            print(f"[recipe:potsdam] PMD(b={pmd_brightness},c={pmd_contrast},"
                  f"s={pmd_saturation},hue={pmd_hue}) cat_max={cat_max_ratio} "
                  f"scale_first={scale_first}")


        self.dual_label = bool(dual_label)
        if self.dual_label and not self.use_noBoundary_labels:
            raise ValueError(
                "dual_label=True requires use_noBoundary_labels=True "
                "(noBoundary is the CE target; complete is the trimap source)."
            )
        if input_norm not in self._NORM_MAP:
            raise ValueError(f"Unknown input_norm={input_norm}. Choose from {list(self._NORM_MAP)}")
        self.input_norm = input_norm


        if tile_ids is not None:
            self.tile_ids = tile_ids
            preset_used = "custom"
        elif split_preset not in self.SPLIT_PRESETS:
            raise ValueError(f"Unknown split_preset={split_preset}. Choose from {list(self.SPLIT_PRESETS)}")
        else:
            train_tiles, val_tiles = self.SPLIT_PRESETS[split_preset]
            self.tile_ids = train_tiles if split == "train" else val_tiles
            preset_used = split_preset
        print(f"[Potsdam split] preset={preset_used}, split={split}, n_tiles={len(self.tile_ids)}")
        print(f"[Potsdam split] tiles={self.tile_ids}")

        img_dir = os.path.join(root, "2_Ortho_RGB")

        self.images: list[str] = []
        self.masks: list[str] = []
        self.complete_masks: list[str] = []

        for tid in self.tile_ids:
            img_name = f"top_potsdam_{tid}_RGB.tif"
            img_path = os.path.join(img_dir, img_name)
            if self.use_noBoundary_labels:


                mask_name = f"top_potsdam_{tid}_label_noBoundary.tif"
                mask_path = os.path.join(root, "5_Labels_for_participants_no_Boundary", mask_name)
            else:
                mask_name = f"top_potsdam_{tid}_label.tif"
                mask_path = os.path.join(root, mask_name)


            complete_path = None
            if self.dual_label:
                complete_name = f"top_potsdam_{tid}_label.tif"
                complete_path = os.path.join(root, complete_name)

            if os.path.exists(img_path) and os.path.exists(mask_path):
                if self.dual_label and (complete_path is None or not os.path.exists(complete_path)):
                    print(f"WARNING: tile {tid} dual_label=True but complete label missing "
                          f"(path={complete_path}); skipping tile")
                    continue
                self.images.append(img_path)
                self.masks.append(mask_path)
                if self.dual_label:
                    self.complete_masks.append(complete_path)
            else:
                print(f"WARNING: tile {tid} not found (img={os.path.exists(img_path)}, mask={os.path.exists(mask_path)})")

        self.num_tiles = len(self.images)
        print(f"Potsdam {split}: {self.num_tiles} tiles x {self.samples_per_tile} samples = {len(self)} total"
              + (f" [dual_label=True]" if self.dual_label else ""))

        mean, std = self._NORM_MAP[self.input_norm]
        self.normalize = transforms.Normalize(mean=mean, std=std)
        print(f"Potsdam input_norm: {self.input_norm}")


        self._map_colors = np.array(list(self.COLOR_MAP.keys()), dtype=np.int32)
        self._map_indices = np.array(list(self.COLOR_MAP.values()), dtype=np.uint8)


        self._cache = bool(cache)
        self._image_cache: dict[int, np.ndarray] = {}
        self._mask_cache: dict[int, np.ndarray] = {}
        self._complete_cache: dict[int, np.ndarray] = {}
        if self._cache:
            print(f"Caching {self.num_tiles} tiles in memory...")
            for i in range(self.num_tiles):
                self._image_cache[i], self._mask_cache[i], complete = self._read_tile(i)
                if self.dual_label:
                    self._complete_cache[i] = complete
                print(f"  [{i+1}/{self.num_tiles}] cached {os.path.basename(self.images[i])}")
            total_mb = (
                sum(v.nbytes for v in self._image_cache.values())
                + sum(v.nbytes for v in self._mask_cache.values())
                + sum(v.nbytes for v in self._complete_cache.values())
            )
            print(f"Cache done: {total_mb / 1024**3:.2f} GB")

    def _read_tile(self, tile_idx: int):
        img = cv2.imread(self.images[tile_idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask_bgr = cv2.imread(self.masks[tile_idx])
        mask = self._color_to_label(mask_bgr, void_clutter=self.dual_label)
        complete = None
        if self.dual_label:
            complete_bgr = cv2.imread(self.complete_masks[tile_idx])
            complete = self._color_to_label(complete_bgr)
        return img, mask, complete

    def _color_to_label(self, mask_bgr: np.ndarray, void_clutter: bool = False) -> np.ndarray:
        h, w = mask_bgr.shape[:2]
        pixels = mask_bgr.reshape(-1, 3).astype(np.int32)

        is_black = (pixels.sum(axis=1) == 0)
        dists = ((pixels[:, None, :] - self._map_colors[None, :, :]) ** 2).sum(axis=2)
        nearest = dists.argmin(axis=1)
        labels = self._map_indices[nearest].astype(np.int32).copy()

        if void_clutter:
            is_red = (pixels[:, 0] == 0) & (pixels[:, 1] == 0) & (pixels[:, 2] == 255)
            labels[is_red] = 255
        labels[is_black] = 255
        return labels.reshape(h, w).astype(np.int64)

    def __len__(self) -> int:
        return self.num_tiles * self.samples_per_tile

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tile_idx = idx % self.num_tiles

        if self._cache:
            image = self._image_cache[tile_idx].copy()
            mask = self._mask_cache[tile_idx].copy()
            complete = self._complete_cache[tile_idx].copy() if self.dual_label else None
        else:
            image, mask, complete = self._read_tile(tile_idx)

        if self.transform and self.split == "train":
            if self.dual_label:
                image, mask, complete = self._train_augment_dual(image, mask, complete)
            else:
                image, mask = self._train_augment(image, mask)
        else:
            image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            if self.dual_label:
                complete = cv2.resize(complete, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image = self.normalize(image)
        mask = torch.from_numpy(mask).long()
        if self.dual_label:
            complete = torch.from_numpy(complete).long()
            return image, mask, complete
        return image, mask

    def _train_augment_dual(
        self, image: np.ndarray, mask: np.ndarray, complete: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        sz = self.image_size

        if self.scale_first:
            from transforms import scale_first_resize, sample_crop_with_ratio
            image, mask, complete = scale_first_resize(image, [mask, complete])
            h, w = image.shape[:2]
            if h >= sz and w >= sz:
                top, left = sample_crop_with_ratio(
                    h, w, sz, mask=mask, ignore_idx=self.IGNORE_INDEX,
                    num_classes=self.NUM_CLASSES, cat_max_ratio=self.cat_max_ratio)
            else:
                top, left = 0, 0
            image = image[top:top + sz, left:left + sz]
            mask = mask[top:top + sz, left:left + sz]
            complete = complete[top:top + sz, left:left + sz]
        else:

            if h >= sz and w >= sz:
                top = random.randint(0, h - sz)
                left = random.randint(0, w - sz)
            else:
                top, left = 0, 0
            image = image[top:top + sz, left:left + sz]
            mask = mask[top:top + sz, left:left + sz]
            complete = complete[top:top + sz, left:left + sz]


        k = random.choice([0, 1, 2, 3])
        if k > 0:
            image = np.rot90(image, k=k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
            complete = np.rot90(complete, k=k, axes=(0, 1)).copy()


        if random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
            complete = np.flip(complete, axis=1).copy()
        if random.random() > 0.5:
            image = np.flip(image, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
            complete = np.flip(complete, axis=0).copy()


        if not self.scale_first and random.random() > 0.5:
            scale = random.uniform(0.5, 2.0)
            new_h, new_w = int(sz * scale), int(sz * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            complete = cv2.resize(complete, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            if new_h >= sz and new_w >= sz:
                top = random.randint(0, new_h - sz)
                left = random.randint(0, new_w - sz)
            else:
                top, left = 0, 0
            image = image[top:top + sz, left:left + sz]
            mask = mask[top:top + sz, left:left + sz]
            complete = complete[top:top + sz, left:left + sz]

        image = cv2.resize(image, (sz, sz), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (sz, sz), interpolation=cv2.INTER_NEAREST)
        complete = cv2.resize(complete, (sz, sz), interpolation=cv2.INTER_NEAREST)

        if self.pmd is not None:
            image = self.pmd(image)

        return image, mask, complete

    def _train_augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        sz = self.image_size

        if self.scale_first:
            from transforms import scale_first_resize, sample_crop_with_ratio
            image, mask = scale_first_resize(image, [mask])
            h, w = image.shape[:2]
            if h >= sz and w >= sz:
                top, left = sample_crop_with_ratio(
                    h, w, sz, mask=mask, ignore_idx=self.IGNORE_INDEX,
                    num_classes=self.NUM_CLASSES, cat_max_ratio=self.cat_max_ratio)
            else:
                top, left = 0, 0
        else:

            if h >= sz and w >= sz:
                top = random.randint(0, h - sz)
                left = random.randint(0, w - sz)
            else:
                top, left = 0, 0
        image = image[top:top + sz, left:left + sz]
        mask = mask[top:top + sz, left:left + sz]


        k = random.choice([0, 1, 2, 3])
        if k > 0:
            image = np.rot90(image, k=k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k=k, axes=(0, 1)).copy()


        if random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        if random.random() > 0.5:
            image = np.flip(image, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()


        if not self.scale_first and random.random() > 0.5:
            scale = random.uniform(0.5, 2.0)
            new_h, new_w = int(sz * scale), int(sz * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            if new_h >= sz and new_w >= sz:
                top = random.randint(0, new_h - sz)
                left = random.randint(0, new_w - sz)
            else:
                top, left = 0, 0
            image = image[top:top + sz, left:left + sz]
            mask = mask[top:top + sz, left:left + sz]

        image = cv2.resize(image, (sz, sz), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (sz, sz), interpolation=cv2.INTER_NEAREST)

        if self.pmd is not None:
            image = self.pmd(image)

        return image, mask
