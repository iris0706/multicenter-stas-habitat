# Code release 0.1.1 — 2026-09-15

- Prepared local package v2 from the reviewed local candidate, at the author's
  request to replace the previous repository with this package and a fresh Git
  history. Previous repository code is not part of this package.
- Retained the repository's MIT license and added public-repository metadata.
- Retained all documented missing-source and imaging-validation limitations.
- Added ignore rules for clinical inputs, generated outputs, weights and secrets.
- No numerical, preprocessing or model implementation was changed.
- Updated `README.md`, `README_zh.md`, `VALIDATION.md`, and the version string;
  added `LICENSE` and `.gitignore`; replaced the pending-license marker.

# Historical local preparation: release candidate 0.1.0

Prepared on 2026-09-15 from the archived study code, without training or modifying
any frozen results. This is a local preparation, not a public release.

- Extracted the deterministic CT/mask transforms, training augmentations, and
  habitat wrapper; removed private project-context docstrings and unrelated models.
- Restricted DenseNet construction to the current binary 3D one/five-channel designs.
- Extracted the original bootstrap, midrank/DeLong covariance, calibration, and
  decision-curve numerical kernels. Added a portable four-method CSV interface.
- Added strict input validation, non-overwriting output handling, safe JSON
  thresholds, a degenerate-covariance status, and full-family Holm handling.
- Added a new, separately identified frozen-centroid assignment adapter and
  synthetic tests. No original feature-generation parameters were inferred.
- Omitted clinical data, weights, predictions, centroids, and private configurations.
- Left licensing and public release metadata pending; documented incomplete
  original habitat/radiomics source coverage and validation boundaries.
