"""
Models and features: logistic regression (Sklearn/Torch), HMM proxy labels,
Markov heuristics, and run-length feature engineering.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Tuple

# Optional torch
try:
    import torch
    from torch import nn
    _TORCH = True
except Exception:
    _TORCH = False

from sklearn.linear_model import LogisticRegression

def _mps_device():
    if not _TORCH:
        return None
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def fit_logistic_auto(X, y, use_torch_if_available=True, max_epochs=350, lr=0.1, weight_decay=1e-4):
    """Fit logistic regression using Torch (MPS/CPU) if requested and available, else Sklearn."""
    if use_torch_if_available and _TORCH:
        device = _mps_device()
        X_ = torch.tensor(X.values, dtype=torch.float32, device=device)
        y_ = torch.tensor(y.values.reshape(-1, 1), dtype=torch.float32, device=device)
        model = nn.Linear(X_.shape[1], 1).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(max_epochs):
            opt.zero_grad()
            logits = model(X_)
            loss = crit(logits, y_)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_)).cpu().numpy().ravel()
            coef = model.weight.detach().cpu().numpy().ravel()
            intercept = float(model.bias.detach().cpu().numpy().ravel()[0])
        return probs, {"coef": dict(zip(list(X.columns), coef)), "intercept": intercept, "device": str(device)}
    else:
        clf = LogisticRegression(random_state=42, solver='lbfgs', max_iter=1000)
        clf.fit(X, y)
        probs = clf.predict_proba(X)[:, 1]
        return probs, {"coef": dict(zip(list(X.columns), clf.coef_[0])), "intercept": float(clf.intercept_[0]), "device": "sklearn_cpu"}

def baseline_constant_prob(y) -> Tuple[np.ndarray, float]:
    """Return constant-prob baseline (mean of y) and baseline log loss."""
    p = float(np.mean(y))
    return np.full_like(y, p, dtype=float), p

def hmm_state_label(momentum: np.ndarray, thr: float = 0.1):
    """Three-state label from centered momentum."""
    state = np.full(len(momentum), "neutral", dtype=object)
    state[momentum > thr] = "dominant_p1"
    state[momentum < -thr] = "dominant_p2"
    return state

def markov_blowout_prob_row(skill_diff: float,
                            first_point_control: float,
                            quick_hold_rate: float,
                            unreturned_serve_rate: float,
                            early_break_points: float) -> float:
    """RQ2: heuristic Markov-style adjustment for blowout probability."""
    base_prob = 1.0 / (1.0 + np.exp(-skill_diff * 5.0))
    signal_strength = (first_point_control * 0.3 +
                       quick_hold_rate * 0.2 +
                       unreturned_serve_rate * 0.2 +
                       (early_break_points / 3.0) * 0.3)
    adjusted = base_prob + (signal_strength - 0.5) * 0.4
    return float(np.clip(adjusted, 0.01, 0.99))

def markov_with_deuce(skill_diff: float, deuce_frequency: float) -> float:
    """RQ3: skill-only baseline modulated by multiplicative deuce suppression."""
    base_prob = 1.0 / (1.0 + np.exp(-skill_diff * 3.0))
    deuce_effect = -1.5 * deuce_frequency
    adjusted = base_prob * np.exp(deuce_effect)
    return float(np.clip(adjusted, 0.01, 0.99))

# --------- Run-length feature engineering (for RQ4) ----------
def compute_run_lengths(series: np.ndarray) -> np.ndarray:
    """
    Given a 0/1 series (e.g., p1_wins_point), return an array of the current run length
    of 1s at each index (counting consecutive 1s ending at i).
    """
    x = np.asarray(series).astype(int)
    out = np.zeros_like(x, dtype=int)
    run = 0
    for i, v in enumerate(x):
        run = run + 1 if v == 1 else 0
        out[i] = run
    return out

def add_streak_features(point_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds P1 and P2 streak length features within each (match_id, SetNo) sequence.
    - p1_streak_len: consecutive P1 point wins till current point
    - p2_streak_len: consecutive P2 point wins till current point
    - streak_diff:   p1_streak_len - p2_streak_len
    """
    df = point_df.copy()

    def per_group(g):
        p1 = g['p1_wins_point'].astype(int).values
        p2 = 1 - p1
        p1_streak = compute_run_lengths(p1)
        p2_streak = compute_run_lengths(p2)
        g = g.copy()
        g['p1_streak_len'] = p1_streak
        g['p2_streak_len'] = p2_streak
        g['streak_diff'] = g['p1_streak_len'] - g['p2_streak_len']
        return g

    # Ensure forward-compatibility with pandas groupby.apply and keep index simple (0..n-1)
    try:
        df = (df.groupby(['match_id','SetNo'], observed=True, group_keys=False)
                .apply(per_group, include_groups=False))
    except TypeError:
        df = (df.groupby(['match_id','SetNo'], observed=True, group_keys=False)
                .apply(per_group))
    df = df.reset_index(drop=True)
    return df
