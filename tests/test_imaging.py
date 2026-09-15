import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ['torch', 'monai', 'nibabel'])


@unittest.skipUnless(AVAILABLE, 'Imaging dependencies are not installed')
class ImagingTests(unittest.TestCase):
    def test_densenet_forward(self):
        import torch
        from stas_habitat.models import build_densenet
        torch.set_num_threads(2)
        for guided in [False, True]:
            model = build_densenet(guided).eval()
            with torch.no_grad():
                result = model(torch.zeros(1, 5 if guided else 1, 32, 32, 32))
            self.assertEqual(tuple(result.shape), (1, 1))
            self.assertTrue(torch.isfinite(result).all())

    def test_synthetic_nifti_preprocessing(self):
        import nibabel as nib
        from stas_habitat.preprocessing import build_val_transforms
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.full((40, 40, 40), -800, dtype=np.float32)
            mask = np.zeros_like(image)
            mask[12:24, 14:25, 13:23] = 1
            for name, data in [('image', image), ('mask', mask)]:
                nib.save(nib.Nifti1Image(data, np.eye(4)), root/f'{name}.nii.gz')
            cfg = {'preprocess': {'spacing_mm': [1, 1, 1], 'hu_window': [-1000, 400],
                                  'bbox_margin': 16, 'target_size': [96, 96, 96]}}
            output = build_val_transforms(cfg)({name: str(root/f'{name}.nii.gz') for name in ['image', 'mask']})
            self.assertEqual(tuple(output['image'].shape), (1, 96, 96, 96))
            self.assertTrue(0 <= float(output['image'].min()) <= float(output['image'].max()) <= 1)
            self.assertTrue(set(np.unique(output['mask'])).issubset({0., 1.}))

    def test_joint_spatial_augmentation_and_absent_channels(self):
        import torch
        from stas_habitat.habitat_input import HabitatWrapperDataset
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels = np.zeros((16, 16, 16), dtype=np.uint8)
            labels[2:6, 5:8, 4:9] = 1
            labels[8:13, 3:7, 6:10] = 4
            np.save(root/'SYNTHETIC.npy', labels)
            mask = torch.from_numpy((labels > 0).astype(np.float32))[None]
            base = [{'image': mask.clone(), 'mask': mask.clone(), 'patient_id': 'SYNTHETIC'}]
            ds = HabitatWrapperDataset(base, root, 4, augment=True)
            # Isolate spatial transforms to prove CT/mask/map share each draw.
            for transform in ds.augmentation.transforms[-2:]:
                transform.prob = 0
            ds.augmentation.set_random_state(seed=42)
            for _ in range(4):
                sample = ds[0]
                self.assertEqual(tuple(sample['image'].shape), (5, 16, 16, 16))
                np.testing.assert_array_equal(sample['image'][0], sample['mask'][0])
                np.testing.assert_array_equal(sample['image'][1:].sum(0), sample['mask'][0])
                self.assertEqual(float(sample['image'][2:4].sum()), 0.)
            np.testing.assert_array_equal(base[0]['image'], mask)
