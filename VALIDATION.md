# Validation of code release 0.1.1

Checked on 2026-09-15 using Python 3.12.14 on Windows.

## Completed

- Python syntax checks for every Python file.
- Twelve unit tests passed: four for frozen-centroid assignment and fixed
  one-hot channels, eight for input validation and statistical evaluation.
- The synthetic command-line example ran successfully and produced metrics,
  ROC, calibration, DCA, six DeLong/Holm comparisons, and analysis metadata.
- Reusing the existing output directory was rejected. No threshold was fitted
  and no patient-level data were used for testing.
- The extracted bootstrap, midrank, DeLong covariance, Wilson, calibration,
  and decision-curve functions were compared with their archived source ASTs.
- Public files were screened for prohibited data formats, known local paths,
  identifiers, and credential-like assignments. Only explicitly allowed text
  and source files were selected for the ZIP, followed by hash and CRC readback.

## Not completed

Three imaging tests were explicitly skipped: synthetic NIfTI preprocessing,
synchronized augmentation, and DenseNet forward execution. The required
PyTorch/MONAI/nibabel environment was unavailable; a large dependency download
was stopped after slow transfer. Syntax checks and source comparisons are not
substitutes for these runtime checks.

No original clinical pipeline was rerun, no trained model was loaded, and no
reported patient-level prediction or manuscript statistic was changed. Full
end-to-end reproduction remains unavailable because the original habitat
feature-generation/dictionary-fitting and complete radiomics fitting stages
were not found in the inspected archive. The newly added centroid adapter is
not proof of fidelity to those missing stages.

## Tested evaluation environment

NumPy 2.3.5, pandas 3.0.1, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0,
threadpoolctl 3.6.0, narwhals 2.26.0, and cloudpickle 3.1.2.
`requirements-tested-evaluation.txt` records this test environment, **not the
original training environment**. Imaging dependencies remain unpinned and
unverified in this candidate.

The v2 package retains the numerical and imaging implementations from candidate
0.1.0; only release documentation, licensing, ignore rules and the version string
were updated. The repository license is MIT. Public availability is not evidence
of clinical readiness or complete scientific reproducibility. The three imaging
runtime checks remain unverified; this limitation is not closed by publication.
