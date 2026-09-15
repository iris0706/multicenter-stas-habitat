"""Archived MONAI transform operations with portable configuration inputs."""
import numpy as np
import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd, ScaleIntensityRanged,
    CropForegroundd, Resized, EnsureTyped, Lambdad, DeleteItemsd,
    RandFlipd, RandRotate90d, RandGaussianNoised, RandAdjustContrastd,
    MapTransform,
)

KEYS = ["image", "mask"]


def _select_first_channel(x):
    """Select the first channel of multi-channel 4D inputs.
    Shape (C>1, H, W, D) → (1, H, W, D); shape (1, H, W, D) passes through."""
    return x[:1] if x.shape[0] > 1 else x


def _cast_image_fp16(x):
    """LoadImaged 后立刻把 image 体积降到 float16,避免 512³ 量级原图触顶 OOM.

    在 BuildValTransforms 里仅当 cfg.preprocess.early_fp16=true 时启用.
    mask 仍按原 dtype(CropForegroundd 行为不变)."""
    return x.astype(np.float16, copy=False) if x.dtype != np.float16 else x


class ScaleAffineD(MapTransform):
    """Scale spatial affine rows without changing the voxel array."""

    def __init__(self, keys, scale):
        super().__init__(keys)
        self.scale = float(scale)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            value = d[key]
            if not hasattr(value, "affine"):
                raise TypeError(f"{key} has no affine metadata")
            affine = torch.as_tensor(value.affine).clone()
            affine[:3, :] *= self.scale
            value.affine = affine
            d[key] = value
        return d


def build_val_transforms(cfg):
    """Deterministic 9-step chain used by val / external_test / train (then augmented)."""
    pp = cfg["preprocess"]
    hu_lo, hu_hi = pp["hu_window"]
    early_fp16 = bool(pp.get("early_fp16", False))
    transforms = [
        LoadImaged(keys=KEYS),
        EnsureChannelFirstd(keys=KEYS),
        Lambdad(keys=KEYS, func=_select_first_channel),
    ]
    if early_fp16:
        transforms.append(Lambdad(keys=("image",), func=_cast_image_fp16))
    affine_scale = pp.get("affine_scale")
    if affine_scale is not None and float(affine_scale) != 1.0:
        transforms.append(ScaleAffineD(keys=KEYS, scale=affine_scale))
    transforms.extend([
        Spacingd(keys=KEYS, pixdim=tuple(pp["spacing_mm"]), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys="image", a_min=hu_lo, a_max=hu_hi, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=KEYS, source_key="mask", margin=pp["bbox_margin"], allow_smaller=True),
        Resized(keys=KEYS, spatial_size=tuple(pp["target_size"]), mode=("trilinear", "nearest")),
        EnsureTyped(keys=KEYS, dtype=torch.float32),
        DeleteItemsd(keys=["foreground_start_coord", "foreground_end_coord"]),
    ])
    return Compose(transforms)


def build_train_transforms(cfg):
    """val_transforms + 4 conservative random augmentations (3-axis flip / rot90 / noise / contrast)."""
    val_tf = build_val_transforms(cfg)
    return Compose([
        *val_tf.transforms,
        *[RandFlipd(keys=KEYS, prob=0.5, spatial_axis=i) for i in range(3)],
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3),
        RandGaussianNoised(keys="image", prob=0.2, std=0.01),
        RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2)),
    ])
