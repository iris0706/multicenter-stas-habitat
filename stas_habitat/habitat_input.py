"""Archived synchronized wrapper with identifier and label validation guards."""
from pathlib import Path
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from monai.transforms import Compose, RandFlipd, RandRotate90d, RandGaussianNoised, RandAdjustContrastd

class HabitatWrapperDataset(Dataset):
    """Concatenate K one-hot habitat channels after synchronized spatial augmentation."""

    def __init__(self, base, hab_dir, K, augment=False):
        if K != 4:
            raise ValueError("This release uses the fixed four-class dictionary")
        self.base = base
        self.hab_dir = Path(hab_dir)
        self.K = K
        spatial_keys = ["image", "mask", "habitat"]
        self.augmentation = Compose([
            *[RandFlipd(keys=spatial_keys, prob=0.5, spatial_axis=i) for i in range(3)],
            RandRotate90d(keys=spatial_keys, prob=0.5, max_k=3),
            RandGaussianNoised(keys="image", prob=0.2, std=0.01),
            RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2)),
        ]) if augment else None

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = dict(self.base[idx])
        img = sample["image"]
        if not torch.is_tensor(img):
            img = torch.as_tensor(img)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(sample["patient_id"])):
            raise ValueError("Use a safe pseudonymous map identifier")
        f = self.hab_dir / f"{sample['patient_id']}.npy"
        if not f.exists():
            raise FileNotFoundError(f"Missing habitat map: {f}")
        hab = np.load(f, allow_pickle=False)
        if hab.ndim != 3 or not np.isfinite(hab).all() or not np.isin(hab, range(5)).all():
            raise ValueError("Habitat labels must be integers 0 through 4 on a 3D grid")
        if tuple(hab.shape) != tuple(img.shape[1:]):
            raise ValueError(
                f"Habitat/image shape mismatch for {sample['patient_id']}: "
                f"{hab.shape} vs {tuple(img.shape[1:])}"
            )
        sample["image"] = img.float()
        sample["habitat"] = torch.from_numpy(hab.astype(np.float32))[None]
        if self.augmentation is not None:
            sample = self.augmentation(sample)
        hab = torch.as_tensor(sample.pop("habitat"))[0].cpu().numpy()
        onehot = np.stack([(hab == j).astype(np.float32) for j in range(1, self.K + 1)])
        sample["image"] = torch.cat([
            torch.as_tensor(sample["image"]).float(),
            torch.from_numpy(onehot),
        ], dim=0)
        return sample
