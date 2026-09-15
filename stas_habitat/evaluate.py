"""Validate matched predictions and evaluate four methods without retraining."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from ._archived_statistics import bootstrap_auc_ci, _fast_delong, calibration_bins, decision_curve

METHODS = (
    "whole_tumor_radiomics_svm",
    "population_habitat_radiomics_rf",
    "whole_tumor_densenet121",
    "population_habitat_densenet121_syncaug",
)


def validate_predictions(frame):
    required = ["case_id", "label", *METHODS]
    if list(frame.columns) != required:
        raise ValueError("CSV must have exactly these ordered columns: " + ", ".join(required))
    result = frame.copy()
    if result.case_id.isna().any() or result.case_id.astype(str).str.strip().eq("").any():
        raise ValueError("Missing case identifiers")
    result["case_id"] = result.case_id.astype(str).str.strip()
    if result.case_id.duplicated().any():
        raise ValueError("Duplicate case identifiers; one row per matched patient is required")
    for key in ["label", *METHODS]:
        result[key] = pd.to_numeric(result[key], errors="raise")
        if not np.isfinite(result[key].to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite labels/probabilities")
    if not result.label.isin([0, 1]).all():
        raise ValueError("Labels must be exactly 0 or 1, without truncation")
    if min(int((result.label == value).sum()) for value in [0, 1]) < 2:
        raise ValueError("At least two patients in each class are required for paired DeLong")
    if not result[list(METHODS)].ge(0).all().all() or not result[list(METHODS)].le(1).all().all():
        raise ValueError("Probabilities must be in [0, 1]")
    result["label"] = result.label.astype(int)
    return result.sort_values("case_id", kind="stable").reset_index(drop=True)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Holm input must contain finite P values between zero and one")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def paired_delong(y, p_a, p_b):
    order = np.argsort(-y, kind="mergesort")
    aucs, covariance = _fast_delong(np.vstack([p_a, p_b])[:, order], int(y.sum()))
    contrast = np.array([[1.0, -1.0]])
    variance = float((contrast @ covariance @ contrast.T)[0, 0])
    delta = float(aucs[0] - aucs[1])
    # Degenerate covariance cannot support the normal approximation. Unlike the
    # archived routine, return an explicit status instead of dividing by zero.
    if not np.isfinite(variance) or variance <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta_auc_a_minus_b": delta,
                "delta_ci_low": np.nan, "delta_ci_high": np.nan, "se": np.nan,
                "z": np.nan, "delong_p": np.nan, "status": "degenerate_covariance"}
    se = float(np.sqrt(variance))
    z = delta / se
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta_auc_a_minus_b": delta,
            "delta_ci_low": delta - 1.96 * se, "delta_ci_high": delta + 1.96 * se,
            "se": se, "z": z, "delong_p": float(2 * (1 - norm.cdf(abs(z)))), "status": "ok"}


def evaluate(frame, thresholds=None, bins=10):
    frame = validate_predictions(frame)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    if thresholds is not None:
        if set(thresholds) != set(METHODS):
            raise ValueError("Supply one locked threshold for each method")
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not np.isfinite(v) or not 0 <= v <= 1 for v in thresholds.values()):
            raise ValueError("Locked thresholds must be finite numbers in [0, 1]")
    y = frame.label.to_numpy(dtype=int)
    metric_rows, roc_rows, calibration_rows, dca_rows, comparisons = [], [], [], [], []
    grid = np.round(np.arange(0.05, 0.6001, 0.005), 3)
    for key in METHODS:
        p = frame[key].to_numpy(dtype=float)
        low, high, valid = bootstrap_auc_ci(y, p)
        row = {"method": key, "n": len(y), "positive": int(y.sum()), "auc": roc_auc_score(y, p),
               "auc_ci_low": low, "auc_ci_high": high, "bootstrap_valid": valid,
               "auprc_average_precision": average_precision_score(y, p), "brier_score": brier_score_loss(y, p)}
        if thresholds is not None:
            threshold = thresholds[key]
            pred = p >= threshold
            tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
            fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
            row.update(threshold=threshold, tp=tp, fp=fp, fn=fn, tn=tn,
                       sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                       ppv=tp / (tp + fp) if tp + fp else np.nan,
                       npv=tn / (tn + fn) if tn + fn else np.nan)
        metric_rows.append(row)
        fpr, tpr, threshold = roc_curve(y, p)
        roc_rows.extend({"method": key, "fpr": f, "tpr": t, "threshold": z} for f, t, z in zip(fpr, tpr, threshold))
        cb = calibration_bins(y, p, bins)
        row['expected_calibration_error'] = float(np.average(
            np.abs(cb.observed_frequency - cb.mean_predicted_probability), weights=cb.bin_n))
        # Preserve point estimates; no error bars or inset data are exported.
        calibration_rows.extend({"method": key, **{k: v for k, v in r.items() if "ci_" not in k}}
                                for r in cb.to_dict("records"))
        model, all_curve, none_curve = decision_curve(y, p, grid)
        dca_rows.extend({"method": key, "threshold": t, "net_benefit": m, "treat_all": a, "treat_none": n}
                        for t, m, a, n in zip(grid, model, all_curve, none_curve))
    for a, b in itertools.combinations(METHODS, 2):
        comparisons.append({"method_a": a, "method_b": b,
                            **paired_delong(y, frame[a].to_numpy(), frame[b].to_numpy())})
    # Keep the six-comparison family intact. Do not silently adjust a smaller
    # family when any comparison has an undefined normal approximation.
    if all(row["status"] == "ok" for row in comparisons):
        adjusted = holm_adjust([row["delong_p"] for row in comparisons])
        for row, value in zip(comparisons, adjusted):
            row.update(holm_p=float(value), holm_status="ok")
    else:
        for row in comparisons:
            row.update(holm_p=np.nan, holm_status="not_computed_due_to_undefined_family_member")
    return {"metrics": pd.DataFrame(metric_rows), "roc": pd.DataFrame(roc_rows),
            "calibration": pd.DataFrame(calibration_rows), "dca": pd.DataFrame(dca_rows),
            "delong_holm": pd.DataFrame(comparisons)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new, nonexisting output directory")
    parser.add_argument("--cohort", required=True, choices=["training", "internal_validation", "external_test"])
    parser.add_argument("--thresholds", type=Path, help="JSON of already locked validation-derived thresholds; never selected here")
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions, dtype={"case_id": "string"})
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8")) if args.thresholds else None
    result = evaluate(frame, thresholds, bins=8 if args.cohort == "internal_validation" else 10)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, table in result.items():
        table.insert(0, "cohort", args.cohort)
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    metadata = {"cohort": args.cohort, "bootstrap_draws": 1000, "bootstrap_seed": 42,
                "bootstrap_ci": "nonparametric patient-level percentile 2.5/97.5",
                "resampling_order": "case_id lexicographic after whitespace trimming",
                "warning": "Case ordering can change finite-bootstrap endpoints; this adapter does not replace frozen study metrics.",
                "thresholds_supplied": thresholds is not None, "thresholds_fitted": False,
                "clinical_deployment_validated": False}
    (args.output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Evaluation complete; outputs are local and may contain sensitive aggregate information.")


if __name__ == "__main__":
    main()
