# CT habitat guided STAS research code

Code release v0.1.1 (local package v2).
Repository: https://github.com/iris0706/multicenter-stas-habitat
License: MIT; see `LICENSE`. Dependencies retain their respective licenses.

## Included scope

- CT and mask preprocessing extracted from the archived MONAI transform chain.
- Fixed H1-H4 channel assembly and synchronized spatial augmentation extracted
  from the archived habitat wrapper.
- Single-channel and five-channel 3D DenseNet-121 architecture constructors.
- Four-method prediction evaluation: AUC, 1,000 nonparametric patient-level
  bootstrap draws (seed 42), percentile confidence intervals, average precision,
  Brier score, ROC coordinates, quantile calibration, decision curves, and six
  paired DeLong comparisons with Holm correction.
- A newly written portable nearest-centroid adapter accepting externally
  supplied training-fitted standardization parameters and four frozen centroids.
  It does not construct the feature maps, fit K-means, or replace the archived
  preprocessing pipeline.

## Important limits

This is **not a complete end-to-end reproduction of the study**. The inspected
archive did not contain the complete original voxel feature-map generation and
habitat dictionary-fitting implementation, or the full radiomics extraction,
feature selection, missing-feature imputation, and SVM/random-forest fitting
pipelines. Their trained parameters are not included. The two machine-learning
methods can be evaluated from supplied probabilities but cannot be retrained
from this package. No substitute classifiers or guessed parameters are supplied.

No patient images, masks, clinical tables, patient identifiers, predictions,
frozen centroids, fitted imputers, model weights, private configurations, or
machine-specific paths are included. The original training environment is not
reconstructed by the dependency lists. See `VALIDATION.md` for the actual checks
and environment. Dependencies are installed separately, not bundled.

## Install and test

Use Python 3.12 in a separate environment. Run commands from this package folder:

```bash
python -m pip install -r requirements-evaluation.txt
python -m unittest discover -s tests -v
python examples/make_synthetic_predictions.py --output synthetic_predictions.csv
python -m stas_habitat.evaluate --predictions synthetic_predictions.csv --cohort external_test --output-dir synthetic_results
```

The example generates fictitious records, not study results. Output paths must
not exist; files are never uploaded. For imaging functions install
`requirements-imaging.txt`. Imaging tests skip explicitly when dependencies are
not installed; a skipped test is not evidence of imaging validation.

## Prediction format and statistics

The CSV contains one matched patient per row with these exact ordered columns:

```text
case_id,label,whole_tumor_radiomics_svm,population_habitat_radiomics_rf,whole_tumor_densenet121,population_habitat_densenet121_syncaug
```

Labels must be 0/1, all four probabilities finite and in [0,1], and identifiers
nonempty and unique. Keep real input CSV files in controlled local storage and
out of public repositories. This wide format enforces common rows but cannot
verify that the upstream probabilities were originally assigned to the correct
patients; that remains the data owner's responsibility.

The adapter sorts case identifiers before resampling. Different row order or
library versions can change finite-bootstrap endpoints. Use the original frozen
predictions and original ordering to reproduce exact reported confidence limits;
this package does not overwrite or certify the manuscript's frozen results.
Single-class bootstrap samples are skipped, and the valid draw count is reported.
AUPRC is average precision, not trapezoidal PR area. DeLong difference intervals
use a normal approximation; the primary per-model AUC intervals are bootstrap
percentiles. When any paired variance is undefined/nonpositive, its inference
is flagged and the entire six-test Holm family is left uncomputed. No silent
reduction in the number of comparisons is performed.

Optional `--thresholds thresholds.json` accepts one already locked numeric
threshold per method key. This tool never selects a threshold on test data.
Without this file sensitivity, specificity, PPV, and NPV are omitted. Calibration
uses 10 quantile bins for training/test and 8 for internal validation, merging
duplicate boundaries. Calibration exports point estimates without error bars.
DCA uses thresholds 0.05-0.60 in steps of 0.005 and exports no confidence bands.
Neither DCA nor attention visualization establishes clinical utility.

## Imaging use

```python
import json
from stas_habitat.preprocessing import build_val_transforms
from stas_habitat.models import build_densenet

with open("config/preprocessing.json", encoding="utf-8") as f:
    config = json.load(f)
transforms = build_val_transforms(config)
baseline = build_densenet(habitat_guided=False)
habitat_model = build_densenet(habitat_guided=True)
```

`build_val_transforms` accepts dictionaries containing `image` and `mask` NIfTI
paths. Inputs must already be co-registered, use HU values, and have correct
affine metadata. The archived chain selects the first channel of multi-channel
input; verify that it is the intended acquisition channel. It does not perform
new anatomical reorientation or quality assurance on acquisition phase. The
16-voxel context margin is applied after 1-mm resampling, before 96-cubed resizing.

For the archived `HabitatWrapperDataset`, the base dataset must produce a
deterministically transformed image and mask plus a safe pseudonymous
`patient_id`. Supply a separate folder of numeric `.npy` habitat maps named by
these local IDs. Maps must be on the **exact final image grid**, shape 96 x 96 x
96, with labels 0 for background and 1-4 for H1-H4. Matching shape alone does not
prove spatial alignment; verify affine/orientation provenance before converting
to arrays. Do not resize or flip the maps independently. Use deterministic base
transforms even during training; the wrapper jointly augments CT, mask, and map.
Intensity noise/contrast affect CT only. Each model input is CT followed by H1-H4;
missing habitats remain all-zero channels. Do not force every tumor to contain
all four classes. The wrapper preserves the original operations, not the private
cache system; no compatibility with historical cache hashes is claimed.

The architecture constructors return **untrained** models. They are not clinical
prediction tools. Training, checkpoint loading, and prospective deployment are
outside this release.

## Reproducibility and data access

The source-coverage limitations above remain unresolved. This is a partial
research-code release, not a full reproduction package. See `VALIDATION.md` for
completed checks and explicitly skipped imaging tests. Patient data, trained
weights and fitted objects are not publicly available through this repository;
code publication does not authorize their distribution. Cite an immutable commit
identifier when referring to a particular version of this code.

Source lineage and private source hashes are retained in the internal project
audit, not this archive. See `CHANGELOG.md` for release-specific adaptations.
