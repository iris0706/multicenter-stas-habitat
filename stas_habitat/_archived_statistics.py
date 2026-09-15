"""Unmodified numerical kernels extracted from archived study analysis scripts.

Use the validated public interface in evaluate.py; these low-level functions
assume valid arrays and are not an input-validation API.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 42

def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray) -> tuple[float, float, int]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates: list[float] = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        idx = rng.integers(0, len(y), size=len(y))
        if np.unique(y[idx]).size < 2:
            continue
        estimates.append(float(roc_auc_score(y[idx], p[idx])))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high), len(estimates)


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    ranks = np.zeros(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x), dtype=float)
    out[order] = ranks
    return out


def _fast_delong(preds_sorted: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    m = n_pos
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    tx = np.array([_midrank(row) for row in pos])
    ty = np.array([_midrank(row) for row in neg])
    tz = np.array([_midrank(row) for row in preds_sorted])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    covariance = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(covariance)


def wilson_interval(events: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    proportion = events / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    half_width = z * np.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    return float(max(0, center - half_width)), float(min(1, center + half_width))


def calibration_bins(y: np.ndarray, probability: np.ndarray, requested_bins: int) -> pd.DataFrame:
    codes = pd.qcut(pd.Series(probability), q=requested_bins, labels=False, duplicates="drop")
    if codes.isna().all():
        codes = pd.Series(np.zeros(len(probability), dtype=int))
    rows: list[dict[str, float | int]] = []
    for bin_index in sorted(int(code) for code in codes.dropna().unique()):
        mask = codes.to_numpy() == bin_index
        n = int(mask.sum())
        events = int(y[mask].sum())
        observed = events / n
        ci_low, ci_high = wilson_interval(events, n)
        rows.append({
            "bin_index": len(rows) + 1,
            "bin_n": n,
            "events": events,
            "mean_predicted_probability": float(probability[mask].mean()),
            "observed_frequency": float(observed),
            "observed_ci_low": ci_low,
            "observed_ci_high": ci_high,
        })
    return pd.DataFrame(rows)


def decision_curve(y: np.ndarray, probability: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predicted_positive = probability[:, None] >= thresholds[None, :]
    positive = y[:, None] == 1
    negative = ~positive
    true_positive = np.sum(predicted_positive & positive, axis=0)
    false_positive = np.sum(predicted_positive & negative, axis=0)
    odds = thresholds / (1 - thresholds)
    model = true_positive / len(y) - false_positive / len(y) * odds
    prevalence = float(y.mean())
    treat_all = prevalence - (1 - prevalence) * odds
    treat_none = np.zeros_like(thresholds)
    return model.astype(float), treat_all.astype(float), treat_none.astype(float)
