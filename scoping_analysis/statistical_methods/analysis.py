"""
Reusable analysis utilities: likelihood logic, CUSUM, SPRT, runs test,
bootstrap CIs/differences, and calibration helpers.
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, List, Callable
from scipy.stats import chi2, norm
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

# ---- Likelihood ratio based on log-loss (neg log-likelihood proxy) ----
def lr_stat_from_log_losses(n: int, null_log_loss: float, full_log_loss: float, df_diff: int) -> Tuple[float, float]:
    stat = 2 * n * (null_log_loss - full_log_loss)
    p = 1 - chi2.cdf(stat, df=df_diff)
    return stat, p

# ---- CUSUM (Brown–Durbin–Evans style approximation) ----
def cusum_test(residuals: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, bool, float]:
    n = len(residuals)
    res_centered = residuals - np.mean(residuals)
    S = np.cumsum(res_centered)
    stat = np.max(np.abs(S)) / (np.sqrt(n) * (np.std(residuals) + 1e-12))
    critical = norm.ppf(1 - alpha/2) * 1.36
    p_approx = 2 * (1 - norm.cdf(stat / 1.36))
    return stat, critical, (stat > critical), p_approx

# ---- Calibration metrics ----
def ece_brier(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (y_prob > lo) & (y_prob <= hi)
        prop = np.mean(in_bin)
        if prop > 0:
            acc = np.mean(y_true[in_bin])
            conf = np.mean(y_prob[in_bin])
            ece += abs(conf - acc) * prop
    brier = brier_score_loss(y_true, y_prob)
    return float(ece), float(brier)

def calib_curves(y_true: np.ndarray, y_prob_a: np.ndarray, y_prob_b: np.ndarray, n_bins: int = 10):
    fpa, mpa = calibration_curve(y_true, y_prob_a, n_bins=n_bins)
    fpb, mpb = calibration_curve(y_true, y_prob_b, n_bins=n_bins)
    return (fpa, mpa), (fpb, mpb)

# ---- Maximally selected cut-point (two-proportion z) ----
def max_selected_cutpoint(values: np.ndarray, labels: np.ndarray,
                          min_group: int = 20, middle_pct: float = 0.8) -> Tuple[float | None, float]:
    uniq = np.sort(np.unique(values))
    if len(uniq) < 5:
        return None, 1.0
    k = len(uniq)
    s, e = int((1-middle_pct)/2 * k), int((1+(middle_pct))/2 * k)
    cutpoints = uniq[s:e]
    best_stat, best_cut = 0.0, None
    for cut in cutpoints:
        lo = values <= cut
        hi = values > cut
        if lo.sum() < min_group or hi.sum() < min_group:
            continue
        p1, p2 = labels[lo].mean(), labels[hi].mean()
        pooled = (p1*lo.sum() + p2*hi.sum()) / (lo.sum()+hi.sum())
        if 0 < pooled < 1:
            se = np.sqrt(pooled*(1-pooled)*(1/lo.sum() + 1/hi.sum()))
            if se > 0:
                z = abs(p1 - p2) / se
                if z > best_stat:
                    best_stat, best_cut = z, float(cut)
    p_val = 2*(1 - norm.cdf(best_stat)) if best_stat > 0 else 1.0
    return best_cut, float(p_val)

# ---- Wald–Wolfowitz runs test for independence in a binary sequence ----
def runs_test(binary: np.ndarray) -> Tuple[float, float, int, int, int]:
    """
    Wald–Wolfowitz runs test for randomness in a 0/1 sequence.
    Returns (z, p_value, n_runs, n1, n0).
    """
    x = np.asarray(binary).astype(int)
    n1 = int(np.sum(x == 1))
    n0 = int(np.sum(x == 0))
    n = n1 + n0
    if n1 == 0 or n0 == 0:
        return 0.0, 1.0, 1, n1, n0  # degenerate
    # count runs
    n_runs = 1 + int(np.sum(x[1:] != x[:-1]))
    mu = 1 + (2*n1*n0)/n
    var = (2*n1*n0)*(2*n1*n0 - n) / (n**2 * (n-1))
    z = (n_runs - mu) / (np.sqrt(var) + 1e-12)
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(z), float(p), int(n_runs), n1, n0

# ---- Bernoulli SPRT (Sequential Probability Ratio Test) ----
def sprt_bernoulli(x: np.ndarray, p0: float, p1: float, alpha: float, beta: float,
                   max_n: int | None = None) -> Tuple[int, int | None, np.ndarray]:
    """
    Wald SPRT for Bernoulli data.
    Args:
      x: 0/1 array
      p0: null success probability
      p1: alternative success probability
      alpha: Type I error (reject H0 when true)
      beta:  Type II error (fail to reject H0 when H1 true)
      max_n: optional truncate length
    Returns:
      decision:  1 accept H1; 0 accept H0; -1 no decision (truncated)
      t*:       stopping index (0-based) where decision triggered; None if no decision
      llr_path: cumulative log-likelihood ratio path
    """
    x = np.asarray(x).astype(int)
    if max_n is not None:
        x = x[:max_n]
    A = np.log((1 - beta) / alpha)  # upper boundary
    B = np.log(beta / (1 - alpha))  # lower boundary
    # per-observation LLR for Bernoulli
    llr_incr = x * np.log((p1 + 1e-12) / (p0 + 1e-12)) + (1 - x) * np.log((1 - p1 + 1e-12) / (1 - p0 + 1e-12))
    llr_path = np.cumsum(llr_incr)
    # decision
    above = np.where(llr_path >= A)[0]
    below = np.where(llr_path <= B)[0]
    if len(above) > 0:
        return 1, int(above[0]), llr_path
    if len(below) > 0:
        return 0, int(below[0]), llr_path
    return -1, None, llr_path

# ---- Bootstrap difference in metric ----
def bootstrap_metric_diff(y_true: np.ndarray,
                          p_a: np.ndarray,
                          p_b: np.ndarray,
                          metric: Callable[[np.ndarray, np.ndarray], float],
                          B: int = 1000,
                          seed: int = 42) -> Tuple[float, Tuple[float, float], np.ndarray]:
    """
    Bootstrap the difference metric(p_a) - metric(p_b).
    Returns (point_estimate, 95% CI, bootstrap_samples).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(B, dtype=float)
    m_a = metric(y_true, p_a)
    m_b = metric(y_true, p_b)
    point = m_a - m_b
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric(y_true[idx], p_a[idx]) - metric(y_true[idx], p_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), (float(lo), float(hi)), diffs
