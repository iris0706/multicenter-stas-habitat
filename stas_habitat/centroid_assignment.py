"""New portable adapter, not the archived feature-generation implementation.

The caller supplies the original feature maps, training-fitted standardization
parameters, and frozen centroids. This module does not fit or infer them.
"""

import numpy as np


def assign_frozen_habitats(features, tumor_mask, mean, scale, centroids, chunk_size=65536):
    """Assign tumor voxels to four frozen centroids; background remains zero.

    features: (*spatial_shape, 4) in the original feature order.
    mean/scale: (4,) training-derived standardization arrays.
    centroids: (4, 4), in standardized feature space, fixed H1-H4 order.
    A tumor need not contain all four classes. Equal distances use the first
    centroid, matching numpy argmin semantics. No refitting or relabeling.
    """
    x = np.asarray(features, dtype=float)
    mask = np.asarray(tumor_mask)
    mean, scale, centers = (np.asarray(a, dtype=float) for a in (mean, scale, centroids))
    if x.shape != (*mask.shape, 4) or mean.shape != (4,) or scale.shape != (4,) or centers.shape != (4, 4):
        raise ValueError("Expected four feature maps and four four-dimensional centroids")
    if not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("A nonempty binary tumor mask is required")
    if not all(np.isfinite(a).all() for a in (mean, scale, centers)) or (scale <= 0).any():
        raise ValueError("Frozen parameters must be finite and scales positive")
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    mask = mask.astype(bool)
    voxels = x[mask]
    if not np.isfinite(voxels).all():
        raise ValueError("Tumor features contain nonfinite values")
    labels = np.empty(len(voxels), dtype=np.uint8)
    for start in range(0, len(voxels), chunk_size):
        z = (voxels[start:start + chunk_size] - mean) / scale
        distance = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        if not np.isfinite(distance).all():
            raise ValueError("Numerical overflow in centroid distances")
        labels[start:start + chunk_size] = distance.argmin(axis=1) + 1
    result = np.zeros(mask.shape, dtype=np.uint8)
    result[mask] = labels
    return result


def one_hot_habitats(labels):
    """Four channels in H1-H4 order; absent classes yield all-zero channels."""
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.isfinite(labels).all() or not np.isin(labels, range(5)).all():
        raise ValueError("Expected a 3D label map containing integers 0 through 4")
    return np.stack([(labels == j).astype(np.float32) for j in range(1, 5)])
