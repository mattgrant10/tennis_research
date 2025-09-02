"""
RQ7–RQ10: Market Analysis & Model Validation
--------------------------------------------
- RQ7: Surface dependence in signal effects
- RQ8: Head-to-head matchup asymmetries
- RQ9: Market adjustment to early signals
- RQ10: Signals-only vs IID baseline comparison

All outputs written to scoping_analysis/output/.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score

from ..core.utils import Timer, log_message
from ..core.data_handler import compute_early_signals
from ..statistical_methods.analysis import (
    lr_stat_from_log_losses, ece_brier, calib_curves, bootstrap_metric_diff
)
from ..statistical_methods.models import fit_logistic_auto

# ------------------------------
# RQ7: Surface dependence in signal effects
# ------------------------------
def analyze_rq7_surface_dependence(match_stats: pd.DataFrame,
                                   point_df: pd.DataFrame,
                                   alpha: float,
                                   out_dir: Path,
                                   dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ7: SURFACE DEPENDENCE IN SIGNAL EFFECTS")
    print("="*100)
    print("H0: Early-signal effects do not vary by surface")
    print("H1: Early-signal effects vary significantly across surfaces")
    print("-"*100)

    log_message("Starting RQ7: surface dependence", "info")

    early = compute_early_signals(point_df)
    m = match_stats.merge(early, on='match_id', how='left').dropna(subset=[
        'first_point_control','quick_hold_rate','unreturned_serve_rate'
    ])
    y = m['blowout_occurred'].astype(int).values

    # Base without interactions
    X_base = pd.get_dummies(m[['skill_difference','surface',
                               'first_point_control','quick_hold_rate','unreturned_serve_rate']], drop_first=True)
    # With interactions (signals * surface dummies)
    surface_cols = [c for c in X_base.columns if c.startswith('surface_')]
    for s in surface_cols:
        for sig in ['first_point_control','quick_hold_rate','unreturned_serve_rate']:
            X_base[f'{sig}__x__{s}'] = X_base[s] * X_base[sig]

    # partition into (no interaction) and (with interaction)
    X0 = X_base[[c for c in X_base.columns if '__x__' not in c]]
    X1 = X_base

    p0, meta0 = fit_logistic_auto(X0, pd.Series(y), use_torch_if_available=False)
    l0 = log_loss(y, p0)
    p1, meta1 = fit_logistic_auto(X1, pd.Series(y), use_torch_if_available=False)
    l1 = log_loss(y, p1)

    df_diff = len([c for c in X1.columns if '__x__' in c])
    stat, p = lr_stat_from_log_losses(len(y), l0, l1, df_diff=df_diff)
    print(f"📈 LR(no interactions vs interactions): stat={stat:.3f}, p={p:.6f}")

    # Visualization: partial effects by surface
    _viz_rq7(m, X_base, p1, out_dir, dpi)

    # Report
    _export_rq7_report(out_dir, {
        'lr_stat': stat, 'lr_p': p, 'df_diff': df_diff, 'significant': (p < alpha)
    })
    return {
        'overall_decision': (p < alpha),
        'summary': {'methods_significant': int(p < alpha), 'total_methods': 1}
    }

def _viz_rq7(m: pd.DataFrame, X: pd.DataFrame, prob: np.ndarray, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    fig.suptitle("RQ7: Surface Dependence", fontsize=16, y=0.98)

    # Reliability per surface
    for s in m['surface'].dropna().unique():
        mask = (m['surface'] == s)
        axes[0].scatter(prob[mask], m.loc[mask,'blowout_occurred'].astype(int), s=10, alpha=0.25, label=s)
    axes[0].set_title("Predicted vs Outcome by Surface")
    axes[0].legend()

    # Mean blowout rate by decile and surface
    m = m.copy(); m['prob'] = prob
    m['decile'] = pd.qcut(m['prob'], q=10, labels=False, duplicates='drop')
    g = m.groupby(['surface','decile'])['blowout_occurred'].mean().reset_index()
    for s in g['surface'].unique():
        gs = g[g['surface']==s]
        axes[1].plot(gs['decile'], gs['blowout_occurred'], 'o-', label=s)
    axes[1].set_title("Blowout rate by decile and surface"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = out_dir / "rq7_surface_dependence.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    print(f"   ✅ Visualization exported: {out}")

def _export_rq7_report(out_dir: Path, res: dict):
    out = out_dir / "rq7_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ7: SURFACE DEPENDENCE - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"LR: stat={res['lr_stat']:.3f}, df={res['df_diff']}, p={res['lr_p']:.6f}\n")
        f.write("OVERALL: " + ("REJECT H0 (surface-specific effects present)" if res['significant'] else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")

# ------------------------------
# RQ8: Head-to-head matchup asymmetries
# ------------------------------
def analyze_rq8_h2h_asymmetries(match_stats: pd.DataFrame,
                                point_df: pd.DataFrame,
                                alpha: float,
                                out_dir: Path,
                                dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ8: HEAD-TO-HEAD MATCHUP ASYMMETRIES")
    print("="*100)
    print("H0: No pair-specific asymmetry beyond skill differences")
    print("H1: Some pairs show systematic residual asymmetry")
    print("-"*100)

    log_message("Starting RQ8: H2H asymmetries", "info")

    if not {'P1Name','P2Name'}.issubset(point_df.columns):
        print("⚠️  Player names not found; RQ8 will be skipped (needs P1Name/P2Name).")
        _export_rq8_report(out_dir, {'skipped': True})
        return {'overall_decision': False, 'summary': {'methods_significant': 0, 'total_methods': 0}}

    # Residualize blowout vs skill using logistic, then aggregate residuals by unordered pair
    m = match_stats.copy()
    y = m['blowout_occurred'].astype(int).values
    X = m[['skill_difference']].copy()
    clf = LogisticRegression(random_state=42, max_iter=500)
    clf.fit(X, y)
    p = clf.predict_proba(X)[:,1]
    resid = y - p
    m = m.assign(resid=resid)

    # Build unordered pair key from point_df by taking first names per match
    first_names = (point_df.groupby('match_id')[['P1Name','P2Name']].agg(lambda s: s.dropna().astype(str).head(1).tolist())
                   .applymap(lambda lst: lst[0] if lst else np.nan).reset_index())
    m = m.merge(first_names, on='match_id', how='left')
    m['pair_key'] = m.apply(lambda r: tuple(sorted([str(r.get('P1Name','P1')), str(r.get('P2Name','P2'))])), axis=1)

    g = m.groupby('pair_key')['resid'].agg(['mean','count']).reset_index()
    # Identify pairs with enough meetings
    g = g[g['count'] >= 3].copy()
    if g.empty:
        print("No pairs with ≥3 meetings; skipping significance step.")
        _export_rq8_report(out_dir, {'skipped': True})
        return {'overall_decision': False, 'summary': {'methods_significant': 0, 'total_methods': 0}}

    # Test mean residuals by bootstrap across matches inside each pair (one-sample test)
    rng = np.random.default_rng(42)
    sig_pairs = []
    for _, row in g.iterrows():
        pk = row['pair_key']
        resid_pk = m.loc[m['pair_key']==pk, 'resid'].values
        if len(resid_pk) < 3:
            continue
        B = 2000
        bs = np.empty(B)
        for b in range(B):
            samp = rng.choice(resid_pk, size=len(resid_pk), replace=True)
            bs[b] = np.mean(samp)
        p_two_sided = 2*min(np.mean(bs <= 0), np.mean(bs >= 0))
        if p_two_sided < alpha:
            sig_pairs.append((pk, row['mean'], row['count'], p_two_sided))
    sig = len(sig_pairs) > 0

    _export_rq8_report(out_dir, {'skipped': False, 'significant_pairs': sig_pairs})
    return {'overall_decision': sig, 'summary': {'methods_significant': int(sig), 'total_methods': 1}}

def _export_rq8_report(out_dir: Path, res: dict):
    out = out_dir / "rq8_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ8: HEAD-TO-HEAD ASYMMETRIES - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        if res.get('skipped', False):
            f.write("Skipped: player names not available or insufficient meetings.\n")
        else:
            f.write("Significant pairs (pair_key, mean residual, n, p):\n")
            for pk, mu, n, p in res.get('significant_pairs', []):
                f.write(f"  {pk}: mean={mu:+.4f}, n={n}, p={p:.6f}\n")
    print(f"   ✅ Report exported: {out}")

# ------------------------------
# RQ9: Market adjustment to early signals
# ------------------------------
def analyze_rq9_market_adjustment(match_stats: pd.DataFrame,
                                  point_df: pd.DataFrame,
                                  alpha: float,
                                  out_dir: Path,
                                  dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ9: MARKET ADJUSTMENT TO EARLY SIGNALS")
    print("="*100)
    print("H0: Market-implied blowout probabilities adjust fully by G3")
    print("H1: Detectable under/over-adjustment relative to early-signal model")
    print("-"*100)

    log_message("Starting RQ9: market adjustment", "info")

    # We expect optional 'market_pre'/'market_post_g3' probabilities; fallback is baseline skill-only model.
    m = match_stats.copy()
    early = compute_early_signals(point_df)
    m = m.merge(early, on='match_id', how='left')

    # Build model-based "signals" probability (post G3) and "baseline market proxy" (pre)
    # Pre (market proxy): skill-only logistic
    y = m['blowout_occurred'].astype(int).values
    X_pre = m[['skill_difference']].copy()
    clf_pre = LogisticRegression(random_state=42, max_iter=500).fit(X_pre, y)
    p_pre = clf_pre.predict_proba(X_pre)[:,1]

    # Post G3: include early signals
    X_post = m[['skill_difference','first_point_control','quick_hold_rate','unreturned_serve_rate']].copy()
    X_post = X_post.dropna()
    idx_post = X_post.index
    y_post = m.loc[idx_post,'blowout_occurred'].astype(int).values
    clf_post = LogisticRegression(random_state=42, max_iter=500).fit(X_post, y_post)
    p_post = clf_post.predict_proba(X_post)[:,1]

    # Compare log-loss / ECE: did “market” adjust enough by G3?
    # (market proxy = p_pre[idx_post]; model signals = p_post)
    ll_pre = log_loss(y_post, p_pre[idx_post])
    ll_post = log_loss(y_post, p_post)
    print(f"📈 Log-loss pre (skill proxy): {ll_pre:.6f}  post (signals): {ll_post:.6f}")

    ece_pre, brier_pre = ece_brier(y_post, p_pre[idx_post])
    ece_post, brier_post = ece_brier(y_post, p_post)
    print(f"ECE: pre {ece_pre:.4f} → post {ece_post:.4f} | Brier: pre {brier_pre:.4f} → post {brier_post:.4f}")

    # Bootstrap differences in log-loss (pre - post)
    point, (lo, hi), _ = bootstrap_metric_diff(y_post, p_pre[idx_post], p_post, metric=log_loss, B=1000)
    improved = (lo > 0)  # CI entirely > 0 => post better than pre
    print(f"Bootstrap ΔLL (pre - post): {point:.5f}  95% CI [{lo:.5f}, {hi:.5f}]  => {'Improved' if improved else 'Not conclusive'}")

    _export_rq9_report(out_dir, {
        'll_pre': ll_pre, 'll_post': ll_post,
        'ece_pre': ece_pre, 'ece_post': ece_post,
        'brier_pre': brier_pre, 'brier_post': brier_post,
        'delta_ll_point': point, 'delta_ll_ci': (lo, hi),
        'improved': improved
    })
    return {'overall_decision': improved, 'summary': {'methods_significant': int(improved), 'total_methods': 1}}

def _export_rq9_report(out_dir: Path, res: dict):
    out = out_dir / "rq9_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ9: MARKET ADJUSTMENT - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"Log-loss pre (skill proxy): {res['ll_pre']:.6f}\n")
        f.write(f"Log-loss post (signals):   {res['ll_post']:.6f}\n")
        f.write(f"ECE: pre {res['ece_pre']:.4f} → post {res['ece_post']:.4f}\n")
        f.write(f"Brier: pre {res['brier_pre']:.4f} → post {res['brier_post']:.4f}\n")
        lo, hi = res['delta_ll_ci']
        f.write(f"Bootstrap ΔLL (pre - post): {res['delta_ll_point']:.6f}  95% CI [{lo:.6f}, {hi:.6f}]\n")
        f.write("OVERALL: " + ("REJECT H0 (post improves materially)" if res['improved'] else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")

# ------------------------------
# RQ10: Signals-only vs IID baseline comparison
# ------------------------------
def analyze_rq10_signals_vs_iid(match_stats: pd.DataFrame,
                                point_df: pd.DataFrame,
                                alpha: float,
                                out_dir: Path,
                                dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ10: SIGNALS-ONLY VS IID BASELINE COMPARISON")
    print("="*100)
    print("H0: Signals-only model does not outperform IID baseline")
    print("H1: Signals-only model outperforms IID baseline (out-of-time)")
    print("-"*100)

    log_message("Starting RQ10: signals vs IID baseline", "info")

    early = compute_early_signals(point_df)
    m = match_stats.merge(early, on='match_id', how='left')
    m = m.dropna(subset=['first_point_control','quick_hold_rate','unreturned_serve_rate'])

    y = m['blowout_occurred'].astype(int).values
    X_iid = m[['skill_difference']].copy()
    X_sig = m[['first_point_control','quick_hold_rate','unreturned_serve_rate']].copy()

    # GroupKFold by year to avoid leakage
    years = m['year'].values
    gkf = GroupKFold(n_splits=min(5, len(np.unique(years))))
    ll_iid, ll_sig, auc_iid, auc_sig = [], [], [], []

    for tr, te in gkf.split(m, y, groups=years):
        # fit
        clf_iid = LogisticRegression(random_state=42, max_iter=500).fit(X_iid.iloc[tr], y[tr])
        clf_sig = LogisticRegression(random_state=42, max_iter=500).fit(X_sig.iloc[tr], y[tr])
        # predict
        p_iid = clf_iid.predict_proba(X_iid.iloc[te])[:,1]
        p_sig = clf_sig.predict_proba(X_sig.iloc[te])[:,1]
        # metrics
        ll_iid.append(log_loss(y[te], p_iid))
        ll_sig.append(log_loss(y[te], p_sig))
        auc_iid.append(roc_auc_score(y[te], p_iid))
        auc_sig.append(roc_auc_score(y[te], p_sig))

    # Evaluate mean differences and bootstrap CI on full sample for stability
    p_iid_full = LogisticRegression(random_state=42, max_iter=500).fit(X_iid, y).predict_proba(X_iid)[:,1]
    p_sig_full = LogisticRegression(random_state=42, max_iter=500).fit(X_sig, y).predict_proba(X_sig)[:,1]
    point, (lo, hi), _ = bootstrap_metric_diff(y, p_iid_full, p_sig_full, metric=log_loss, B=1000)
    improved = (point > 0 and lo > 0)

    _viz_rq10(ll_iid, ll_sig, auc_iid, auc_sig, out_dir, dpi)
    _export_rq10_report(out_dir, {
        'cv_ll_iid_mean': float(np.mean(ll_iid)), 'cv_ll_sig_mean': float(np.mean(ll_sig)),
        'cv_auc_iid_mean': float(np.mean(auc_iid)), 'cv_auc_sig_mean': float(np.mean(auc_sig)),
        'delta_ll_point': point, 'delta_ll_ci': (lo, hi),
        'improved': improved
    })
    return {'overall_decision': improved, 'summary': {'methods_significant': int(improved), 'total_methods': 1}}

def _viz_rq10(ll_iid, ll_sig, auc_iid, auc_sig, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    fig.suptitle("RQ10: Signals vs IID (CV)", fontsize=16, y=0.98)
    axes[0].boxplot([ll_iid, ll_sig], labels=['IID','Signals'])
    axes[0].set_title("CV Log-loss"); axes[0].grid(alpha=0.3)
    axes[1].boxplot([auc_iid, auc_sig], labels=['IID','Signals'])
    axes[1].set_title("CV AUC"); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / "rq10_signals_vs_iid.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    print(f"   ✅ Visualization exported: {out}")

def _export_rq10_report(out_dir: Path, res: dict):
    out = out_dir / "rq10_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ10: SIGNALS VS IID - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"CV mean LL: IID {res['cv_ll_iid_mean']:.6f} vs Signals {res['cv_ll_sig_mean']:.6f}\n")
        f.write(f"CV mean AUC: IID {res['cv_auc_iid_mean']:.4f} vs Signals {res['cv_auc_sig_mean']:.4f}\n")
        lo, hi = res['delta_ll_ci']
        f.write(f"Bootstrap ΔLL (IID - Signals): {res['delta_ll_point']:.6f}  95% CI [{lo:.6f}, {hi:.6f}]\n")
        f.write("OVERALL: " + ("REJECT H0 (signals outperform IID)" if res['improved'] else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")
