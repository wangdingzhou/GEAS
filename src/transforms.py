from __future__ import annotations
import random
import numpy as np
import cv2


class PhotoMetricDistortion:
    def __init__(self, brightness_delta: int = 32, contrast_range: tuple = (0.5, 1.5), saturation_range: tuple = (0.5, 1.5), hue_delta: int = 0):
        self.brightness_delta = brightness_delta / 255.0
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, image: np.ndarray) -> np.ndarray:
        was_uint8 = image.dtype == np.uint8
        img = image.astype(np.float32) / (255.0 if was_uint8 else 1.0)
        if random.random() < 0.5:
            img = img + random.uniform(-self.brightness_delta, self.brightness_delta)
        if random.random() < 0.5:
            img = img * random.uniform(*self.contrast_range)
        img_clamped = np.clip(img, 0.0, 1.0).astype(np.float32)
        hsv = cv2.cvtColor(img_clamped, cv2.COLOR_RGB2HSV)
        if random.random() < 0.5:
            hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(*self.saturation_range), 0.0, 1.0)
        if self.hue_delta and random.random() < 0.5:
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-self.hue_delta, self.hue_delta)) % 360.0
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        if was_uint8:
            return np.clip(img * 255.0, 0, 255).astype(np.uint8)
        return img


def sample_crop_with_ratio(h, w, sz, mask=None, ignore_idx=-1, num_classes=6, cat_max_ratio=None, max_attempts=10):
    import random as _random
    top, left = 0, 0
    for _ in range(max_attempts):
        top = _random.randint(0, max(0, h - sz))
        left = _random.randint(0, max(0, w - sz))
        if mask is None or cat_max_ratio is None:
            return top, left
        c = mask[top:top + sz, left:left + sz]
        valid = (c >= 0) & (c != ignore_idx)
        n = int(valid.sum())
        if n == 0:
            return top, left
        counts = np.bincount(c[valid].astype(np.int64), minlength=num_classes)
        if counts.max() / n <= cat_max_ratio:
            return top, left
    return top, left


def scale_first_resize(image, masks, scale_min=0.5, scale_max=2.0):
    import random as _random
    scale = _random.uniform(scale_min, scale_max)
    h, w = image.shape[:2]
    nh, nw = int(h * scale), int(w * scale)
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = [image]
    for m in masks:
        out.append(cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST))
    return out
