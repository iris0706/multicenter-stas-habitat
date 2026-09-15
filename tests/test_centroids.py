import unittest
import numpy as np
from stas_habitat.centroid_assignment import assign_frozen_habitats, one_hot_habitats


class CentroidTests(unittest.TestCase):
    def test_four_fixed_channels_and_absent_class(self):
        labels = np.zeros((4, 4, 4), dtype=int)
        labels[1, 1, 1] = 2
        channels = one_hot_habitats(labels)
        self.assertEqual(channels.shape, (4, 4, 4, 4))
        self.assertEqual(channels[1].sum(), 1)
        self.assertEqual(channels[[0, 2, 3]].sum(), 0)

    def test_nearest_frozen_centroid_and_chunking(self):
        features = np.zeros((2, 2, 2, 4))
        mask = np.ones((2, 2, 2), dtype=int)
        mask[0, 0, 0] = 0
        features[1, 1, 1] = 6
        centers = np.repeat(np.array([0, 2, 4, 6])[:, None], 4, axis=1)
        labels = assign_frozen_habitats(features, mask, np.zeros(4), np.ones(4), centers, 2)
        self.assertEqual(labels[0, 0, 0], 0)
        self.assertEqual(labels[1, 1, 1], 4)
        self.assertEqual(set(np.unique(labels)), {0, 1, 4})

    def test_invalid_label_rejected(self):
        for bad in [1.5, -1, 5, np.nan]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                one_hot_habitats(np.full((2, 2, 2), bad))

    def test_invalid_frozen_parameters_rejected(self):
        with self.assertRaises(ValueError):
            assign_frozen_habitats(np.zeros((2, 2, 2, 4)), np.ones((2, 2, 2)),
                                   np.zeros(4), np.zeros(4), np.zeros((4, 4)))
