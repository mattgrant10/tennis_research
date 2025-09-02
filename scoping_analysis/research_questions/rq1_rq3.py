"""
RQ1–RQ3 analyses + visualizations + report writers.
Maintains your print aesthetics and decision logic.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import log_loss, roc_curve, auc

from ..statistical_methods.models import (
    fit_logistic_auto, baseline_constant_prob, hmm_state_label,
    markov_blowout_prob_row, markov_with_deuce
)
from ..statistical_methods.analysis import (
    lr_stat_from_log_losses, cusum_test, ece_brier, calib_curves,
    max_selected_cutpoint
)
from ..core.utils import Timer, log_message

# ---------- RQ1 ----------
def analyze_rq1(point_df: pd.DataFrame,
                alpha: float,
                use_torch_if_available: bool,
                max_points_sample: int,
                out_dir: Path,
                dpi: int) -> dict:
    print("\n" + "=" * 100)
    print("RQ1: POINT-LEVEL WIN PROBABILITY DRIFT ANALYSIS")
    print("=" * 100)
    print("H0: Point win probability is stationary within sets (dp_k/dk = 0)")
    print("H1: Point win probability drifts with time and event history")
    print("-" * 100)

    log_message("Starting RQ1 analysis: Point-level drift", 'info')

    data = point_df.dropna(subset=['p1_wins_point','server_is_p1','point_in_set']).copy()
    print(f"📊 Analysis dataset: {len(data):,} points from {data['match_id'].nunique():,} matches")

    # Features
    data['recent_momentum'] = data.groupby(['match_id','SetNo'])['p1_wins_point']\
                                  .transform(lambda x: x.rolling(window=5, min_periods=1).mean() - 0.5)
    data['just_broke'] = data.groupby(['match_id','SetNo'])['is_break_point'].transform(lambda x: x.shift(1).fillna(0))
    data['game_length'] = data.groupby(['match_id','SetNo','GameNo']).cumcount() + 1

    feat_drift = ['point_in_set','recent_momentum','just_broke','game_length','server_is_p1']
    y = data['p1_wins_point']

    if len(data) > max_points_sample:
        data = data.sample(n=max_points_sample, random_state=42)
        print(f"📊 Using random sample of {max_points_sample:,} points for analysis")
    else:
        print(f"📊 Using full dataset of {len(data):,} points")

    X_full = data[feat_drift]
    X_null = data[['server_is_p1']]
    y = data['p1_wins_point']

    # Null model
    print("\nFitting null model (server effect only)...")
    null_probs, null_meta = fit_logistic_auto(X_null, y, use_torch_if_available, max_epochs=250, lr=0.1, weight_decay=0.0)
    null_ll = log_loss(y, null_probs)
    print(f"   Device: {null_meta['device']}")

    # Full model
    print("Fitting full model (with drift terms)...")
    full_probs, full_meta = fit_logistic_auto(X_full, y, use_torch_if_available, max_epochs=350, lr=0.1, weight_decay=1e-4)
    full_ll = log_loss(y, full_probs)
    print(f"   Device: {full_meta['device']}")

    n = len(y)
    lr_stat, lr_p = lr_stat_from_log_losses(n, null_ll, full_ll, df_diff=len(feat_drift)-1)

    print(f"\n📈 MODEL RESULTS:")
    print(f"   Null model log loss:     {null_ll:.6f}")
    print(f"   Full model log loss:     {full_ll:.6f}")
    print(f"   Log loss improvement:    {null_ll - full_ll:.6f}")
    print(f"   LR test statistic:       {lr_stat:.4f}")
    print(f"   Degrees of freedom:      {len(feat_drift)-1}")
    print(f"   P-value:                 {lr_p:.8f}")

    print(f"\n📊 COEFFICIENT ESTIMATES:")
    for k, v in full_meta['coef'].items():
        sig = "***" if abs(v) > 0.01 else ("**" if abs(v) > 0.005 else "*")
        print(f"   {k:20s}: {v:8.5f} {sig}")

    drift_coeffs = [full_meta['coef'][c] for c in ['point_in_set','recent_momentum','just_broke','game_length']]
    drift_wald = float(np.sum(np.square(drift_coeffs)))
    drift_p = 1 - __import__('scipy').stats.chi2.cdf(drift_wald, df=len(drift_coeffs))

    print(f"\n🎯 DRIFT TEST RESULTS:")
    print(f"   Joint test statistic:    {drift_wald:.4f}")
    print(f"   Joint p-value:           {drift_p:.8f}")
    print(f"   Significance level:      {alpha}")
    print(f"   Decision:                {'REJECT H0' if drift_p < alpha else 'FAIL TO REJECT H0'}")

    # CUSUM on residuals
    resid = y.values - full_probs
    c_stat, c_crit, c_reject, c_p = cusum_test(resid, alpha=alpha)
    print(f"\n📈 CUSUM TEST RESULTS:")
    print(f"   Test statistic:          {c_stat:.4f}")
    print(f"   Critical value (α={alpha}):  {c_crit:.4f}")
    print(f"   P-value (approximate):   {c_p:.6f}")
    print(f"   Decision:                {'REJECT H0' if c_reject else 'FAIL TO REJECT H0'}")

    # Simple HMM proxy via momentum states
    state = hmm_state_label(data['recent_momentum'].values, thr=0.1)
    data = data.copy()
    data['state'] = state
    state_probs = data.groupby('state')['p1_wins_point'].mean()
    hmm_pred = data['state'].map(state_probs).values
    base_pred, base_p = baseline_constant_prob(y.values)
    base_ll = log_loss(y, base_pred)
    hmm_ll = log_loss(y, hmm_pred)
    rel_improve = (base_ll - hmm_ll) / base_ll

    print(f"\n🎯 MODEL COMPARISON:")
    print(f"   Baseline log loss:       {base_ll:.6f}")
    print(f"   HMM proxy log loss:      {hmm_ll:.6f}")
    print(f"   Relative improvement:     {rel_improve:.4f} ({rel_improve*100:.2f}%)")
    print(f"   Decision:                {'REJECT H0' if rel_improve > 0.01 else 'FAIL TO REJECT H0'}")

    overall = any([drift_p < alpha, c_reject, rel_improve > 0.01])

    # Visualization
    _viz_rq1(data, y, full_probs, out_dir, dpi)

    # Report
    _export_rq1_report(out_dir, {
        "method1": {"null_ll": null_ll, "full_ll": full_ll, "lr_stat": lr_stat, "lr_p": lr_p,
                    "coefficients": full_meta['coef'], "drift_wald": drift_wald, "drift_p": drift_p,
                    "significant": drift_p < alpha},
        "method2": {"cusum_stat": c_stat, "critical": c_crit, "p": c_p, "significant": c_reject},
        "method3": {"baseline_ll": base_ll, "hmm_ll": hmm_ll, "improve": rel_improve,
                    "significant": rel_improve > 0.01},
        "overall": overall
    })

    log_message(f"RQ1 analysis complete: {'REJECT H0' if overall else 'FAIL TO REJECT H0'}", 'info')
    return {
        'overall_decision': overall,
        'summary': {'methods_significant': int(drift_p < alpha) + int(c_reject) + int(rel_improve > 0.01),
                    'total_methods': 3}
    }

def _viz_rq1(df: pd.DataFrame, y: pd.Series, preds: np.ndarray, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(2, 2, figsize=(16,12))
    fig.suptitle('RQ1: Point-Level Win Probability Drift Analysis', fontsize=16, y=0.95)

    viz = df.sample(n=min(10_000, len(df)), random_state=42) if len(df)>1000 else df.copy()
    viz['point_bin'] = pd.cut(viz['point_in_set'], bins=20, labels=False)
    g = viz.groupby('point_bin').agg({'p1_wins_point':'mean','point_in_set':'mean'})
    axes[0,0].plot(g['point_in_set'], g['p1_wins_point'], 'o-', alpha=0.7)
    axes[0,0].axhline(0.5, ls='--', alpha=0.5)
    axes[0,0].set_xlabel('Point Position in Set'); axes[0,0].set_ylabel('P(P1 wins point)')
    axes[0,0].set_title('Win Probability Evolution Within Set'); axes[0,0].grid(alpha=0.3)

    resid = (y.values - preds)
    px = df['point_in_set'].values
    idx = np.random.choice(len(resid), min(1000, len(resid)), replace=False)
    axes[0,1].scatter(px[idx], resid[idx], s=6, alpha=0.35)
    axes[0,1].axhline(0, color='r', alpha=0.6)
    axes[0,1].set_xlabel('Point Position in Set'); axes[0,1].set_ylabel('Residual (A - P)')
    axes[0,1].set_title('Model Residuals by Point Position'); axes[0,1].grid(alpha=0.3)

    st = viz.groupby('point_bin')['state'].apply(lambda x: pd.Series(x.value_counts(normalize=True))).unstack(fill_value=0)
    pos = g['point_in_set']; bottom = np.zeros(len(pos))
    for state_label in ['dominant_p1','neutral','dominant_p2']:
        if state_label in st.columns:
            vals = st[state_label].values
            axes[1,0].fill_between(pos, bottom, bottom + vals, alpha=0.7, label=state_label)
            bottom += vals
    axes[1,0].set_xlabel('Point Position in Set'); axes[1,0].set_ylabel('State Probability')
    axes[1,0].set_title('HMM State Evolution Within Set'); axes[1,0].legend(); axes[1,0].grid(alpha=0.3)

    mbins = pd.cut(viz['recent_momentum'], bins=10, labels=False)
    m = viz.groupby(mbins).agg({'p1_wins_point':'mean','recent_momentum':'mean'})
    axes[1,1].plot(m['recent_momentum'], m['p1_wins_point'], 'o-')
    axes[1,1].axhline(0.5, ls='--', alpha=0.5); axes[1,1].axvline(0, ls=':', alpha=0.5)
    axes[1,1].set_xlabel('Recent Momentum (5-pt avg)'); axes[1,1].set_ylabel('P(P1 wins point)')
    axes[1,1].set_title('Momentum Effect on Point Win Probability'); axes[1,1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / 'rq1_point_drift_analysis.png'
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out_path}")

def _export_rq1_report(out_dir: Path, res: dict):
    out = out_dir / 'rq1_detailed_report.txt'
    with open(out, 'w') as f:
        f.write("="*100 + "\n")
        f.write("RQ1: POINT-LEVEL WIN PROBABILITY DRIFT ANALYSIS - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write("H0: Stationarity within sets; H1: Drift with time/history\n\n")
        f.write("METHOD 1: Logistic Regression (structured time & history)\n")
        f.write(f"LR Statistic: {res['method1']['lr_stat']:.4f}  P={res['method1']['lr_p']:.8f}\n")
        f.write(f"Joint Drift Wald: {res['method1']['drift_wald']:.4f}  P={res['method1']['drift_p']:.8f}\n")
        f.write("Coefficients:\n")
        for k, v in res['method1']['coefficients'].items():
            f.write(f"  {k}: {v:.6f}\n")
        f.write("\nMETHOD 2: CUSUM Change-Point\n")
        f.write(f"CUSUM: {res['method2']['cusum_stat']:.4f} (crit={res['method2']['critical']:.4f})  P≈{res['method2']['p']:.6f}\n")
        f.write("\nMETHOD 3: HMM Proxy\n")
        f.write(f"Baseline LL: {res['method3']['baseline_ll']:.6f}  HMM LL: {res['method3']['hmm_ll']:.6f}  Δ%={res['method3']['improve']*100:.2f}\n")
        f.write("\nOVERALL DECISION: " + ("REJECT H0" if res['overall'] else "FAIL TO REJECT H0") + "\n")
        if res['overall']:
            f.write("Execution levers: shorten MAM window; increase aggressiveness κ_t; dynamic within-set updates.\n")
    print(f"   ✅ Report exported: {out}")

# ---------- RQ2 ----------
def analyze_rq2(match_stats: pd.DataFrame,
                point_df: pd.DataFrame,
                alpha: float,
                out_dir: Path,
                dpi: int) -> dict:
    print("\n" + "=" * 100)
    print("RQ2: EARLY-GAME SIGNALS PREDICTING BLOWOUTS")
    print("=" * 100)
    print("H0: Early indicators have no incremental predictive power over pre-match skill")
    print("H1: Early indicators improve calibrated blowout forecasts by G2-G3")
    print("-" * 100)

    log_message("Starting RQ2 analysis: Early-game signals", 'info')

    # Merge engineered early signals (computed in DataHandler pipeline)
    from ..core.data_handler import compute_early_signals
    early = compute_early_signals(point_df)
    m = match_stats.merge(early, on='match_id', how='left').dropna(subset=['first_point_control','quick_hold_rate'])
    y = m['blowout_occurred'].astype(int).values

    blowout_rate = float(np.mean(y))
    print(f"📊 Analysis dataset: {len(m):,} matches (blowout rate {blowout_rate:.4f})")

    base_feats = ['skill_difference']
    early_feats = ['first_point_control','quick_hold_rate','unreturned_serve_rate','early_break_points']
    X_base = m[base_feats]
    X_full = m[base_feats + early_feats]

    # Base model
    base_probs, base_meta = fit_logistic_auto(X_base, pd.Series(y), use_torch_if_available=False)
    base_ll = log_loss(y, base_probs)

    # Full model
    full_probs, full_meta = fit_logistic_auto(X_full, pd.Series(y), use_torch_if_available=False)
    full_ll = log_loss(y, full_probs)

    stat, p = lr_stat_from_log_losses(len(y), base_ll, full_ll, df_diff=len(early_feats))
    print(f"\n📈 MODEL COMPARISON:")
    print(f"   Base log loss: {base_ll:.6f}")
    print(f"   Full log loss: {full_ll:.6f}")
    print(f"   LR statistic:  {stat:.4f}   P={p:.8f}")
    print("\n📊 COEFFICIENT ESTIMATES (full model):")
    for k, v in full_meta['coef'].items():
        mark = "🎯" if k in early_feats else "📌"
        sig = "***" if abs(v) > 0.1 else ("**" if abs(v) > 0.05 else "*")
        print(f"   {mark} {k:25s}: {v:8.5f} {sig}")

    # Calibration
    ece_b, brier_b = ece_brier(y, np.asarray(base_probs))
    ece_f, brier_f = ece_brier(y, np.asarray(full_probs))
    ece_impr = ece_b - ece_f
    brier_impr = brier_b - brier_f
    print(f"\n📈 CALIBRATION:")
    print(f"   Base ECE {ece_b:.6f} → Full ECE {ece_f:.6f} (Δ={ece_impr:.6f})")
    print(f"   Base Brier {brier_b:.6f} → Full Brier {brier_f:.6f} (Δ={brier_impr:.6f})")
    calib_sig = (ece_impr >= 0.01) and (brier_impr >= 0.02)

    # Markov heuristic
    mk = m.apply(lambda r: markov_blowout_prob_row(
        r['skill_difference'], r['first_point_control'],
        r['quick_hold_rate'], r['unreturned_serve_rate'], r['early_break_points']
    ), axis=1)
    mk = np.asarray(mk)
    mk_ll = log_loss(y, mk)
    mk_improve = (base_ll - mk_ll) / base_ll
    print(f"\n📈 MARKOV HEURISTIC:")
    print(f"   Base LL: {base_ll:.6f} → Markov LL: {mk_ll:.6f} (Rel Δ={mk_improve*100:.2f}%)")
    mk_sig = mk_improve > 0.05

    # Viz + report
    _viz_rq2(m, y, full_probs, base_probs, out_dir, dpi)
    _export_rq2_report(out_dir, {
        "method1": {"base_ll": base_ll, "full_ll": full_ll, "lr_stat": stat, "lr_p": p,
                    "coefficients": full_meta['coef'], "significant": p < alpha},
        "method2": {"ece_impr": ece_impr, "brier_impr": brier_impr, "significant": calib_sig},
        "method3": {"markov_ll": mk_ll, "improve": mk_improve, "significant": mk_sig},
        "overall": any([p < alpha, calib_sig, mk_sig])
    })

    overall = any([p < alpha, calib_sig, mk_sig])
    log_message(f"RQ2 analysis complete: {'REJECT H0' if overall else 'FAIL TO REJECT H0'}", 'info')
    return {
        'overall_decision': overall,
        'summary': {'methods_significant': int(p < alpha) + int(calib_sig) + int(mk_sig),
                    'total_methods': 3}
    }

def _viz_rq2(m: pd.DataFrame, y, full_probs, base_probs, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(2, 2, figsize=(16,12))
    fig.suptitle('RQ2: Early-Game Signals Predicting Blowouts', fontsize=16, y=0.95)

    early_feats = ['first_point_control','quick_hold_rate','unreturned_serve_rate','early_break_points']
    # Simple bar (coeffs are printed in text already)
    # Calibration curves
    (fpF, mpF), (fpB, mpB) = calib_curves(y, full_probs, base_probs, n_bins=10)
    axes[0,1].plot(mpF, fpF, "s-", label="Full Model", markersize=6)
    axes[0,1].plot(mpB, fpB, "o-", label="Base Model", markersize=6)
    axes[0,1].plot([0,1],[0,1],"k:", label="Perfect")
    axes[0,1].set_xlabel('Mean Predicted Probability'); axes[0,1].set_ylabel('Fraction Positive')
    axes[0,1].set_title('Calibration'); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

    # Signal strength vs blowout rate
    m = m.copy()
    m['signal_strength'] = m[['first_point_control','quick_hold_rate','unreturned_serve_rate']].mean(axis=1)
    bins = pd.cut(m['signal_strength'], bins=10, labels=False)
    by = m.groupby(bins)['blowout_occurred'].agg(['mean','count'])
    cx = m.groupby(bins)['signal_strength'].mean()
    valid = (by['count'] >= 10)
    axes[1,0].plot(cx[valid], by.loc[valid,'mean'], 'o-', linewidth=2)
    axes[1,0].set_xlabel('Early Signal Strength'); axes[1,0].set_ylabel('Blowout Rate')
    axes[1,0].set_title('Blowout Rate by Early Signal Strength'); axes[1,0].grid(alpha=0.3)

    # ROC curve
    fprB, tprB, _ = roc_curve(y, base_probs)
    fprF, tprF, _ = roc_curve(y, full_probs)
    axes[1,1].plot(fprB, tprB, label=f'Base (AUC={auc(fprB,tprB):.3f})')
    axes[1,1].plot(fprF, tprF, label=f'Full (AUC={auc(fprF,tprF):.3f})')
    axes[1,1].plot([0,1],[0,1],'k--',alpha=0.5)
    axes[1,1].set_xlabel('FPR'); axes[1,1].set_ylabel('TPR'); axes[1,1].set_title('ROC'); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

    # Minimal bar to show presence of early features (kept simple)
    vals = [m[col].mean() if col in m.columns else 0 for col in early_feats]
    axes[0,0].bar([c.replace('_','\n').title() for c in early_feats], vals, alpha=0.7)
    axes[0,0].set_title('Early Signal Levels (Means)'); axes[0,0].axhline(0, color='k', lw=0.5)

    fig.tight_layout()
    out_path = out_dir / 'rq2_early_signals_analysis.png'
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out_path}")

def _export_rq2_report(out_dir: Path, res: dict):
    out = out_dir / 'rq2_detailed_report.txt'
    with open(out, 'w') as f:
        f.write("="*100 + "\n")
        f.write("RQ2: EARLY-GAME SIGNALS PREDICTING BLOWOUTS - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write("H0: No incremental power; H1: Early signals improve forecasts by G2–G3\n\n")
        f.write("METHOD 1: Constrained Logistic Regression\n")
        f.write(f"LR: {res['method1']['lr_stat']:.4f}  P={res['method1']['lr_p']:.8f}\n")
        f.write("Coefficients:\n")
        for k, v in res['method1']['coefficients'].items():
            f.write(f"  {k}: {v:.6f}\n")
        f.write("\nMETHOD 2: Calibration\n")
        f.write(f"ECE Δ={res['method2']['ece_impr']:.6f}; Brier Δ={res['method2']['brier_impr']:.6f}\n")
        f.write("\nMETHOD 3: Game-level Markov (heuristic)\n")
        f.write(f"Rel improvement: {res['method3']['improve']*100:.2f}%\n")
        f.write("\nOVERALL DECISION: " + ("REJECT H0" if res['overall'] else "FAIL TO REJECT H0") + "\n")
        if res['overall']:
            f.write("Execution levers: define earliest entry window; raise trade gates on stability; integrate G1–G3 features.\n")
    print(f"   ✅ Report exported: {out}")

# ---------- RQ3 ----------
def analyze_rq3(match_stats: pd.DataFrame,
                alpha: float,
                n_bootstrap: int,
                out_dir: Path,
                dpi: int) -> dict:
    print("\n" + "=" * 100)
    print("RQ3: DEUCE FREQUENCY SUPPRESSING BLOWOUT ODDS")
    print("=" * 100)
    print("H0: Deuce share has zero marginal effect on blowout probability")
    print("H1: Higher deuce frequency suppresses blowout odds (negative effect)")
    print("-" * 100)

    log_message("Starting RQ3 analysis: Deuce frequency effect", 'info')

    m = match_stats.dropna(subset=['deuce_frequency','skill_difference']).copy()
    y = m['blowout_occurred'].astype(int).values
    print(f"📊 Analysis dataset: {len(m):,} matches")
    print(f"   Deuce frequency range: {m['deuce_frequency'].min():.3f}–{m['deuce_frequency'].max():.3f}")
    print(f"   Mean deuce frequency:  {m['deuce_frequency'].mean():.3f}")
    print(f"   Blowout rate:          {np.mean(y):.3f}")

    # Logistic (deuce + controls)
    from sklearn.linear_model import LogisticRegression
    X = m[['deuce_frequency','skill_difference','total_games']].copy()
    clf = LogisticRegression(random_state=42, max_iter=500)
    clf.fit(X, y)
    deuce_coef = float(clf.coef_[0][0])

    # Bootstrap SE
    rng = np.random.default_rng(42)
    bs = np.empty(n_bootstrap, dtype=float)
    with Timer("Bootstrap deuce coefficient"):
        for i in range(n_bootstrap):
            idx = rng.integers(0, len(X), size=len(X))
            xb, yb = X.iloc[idx], y[idx]
            cb = LogisticRegression(random_state=42, max_iter=300)
            cb.fit(xb, yb)
            bs[i] = cb.coef_[0][0]
            if (i+1) % max(10, n_bootstrap//10) == 0:
                print(f"   Boot {i+1}/{n_bootstrap}  coef≈{bs[:i+1].mean():+.4f}")

    se = float(np.std(bs, ddof=1))
    z = (deuce_coef / (se + 1e-12)) if se>0 else 0.0
    p = 2*(1 - __import__('scipy').stats.norm.cdf(abs(z)))

    print(f"\n📈 DEUCE EFFECT:")
    print(f"   Coef: {deuce_coef:+.6f} ± {se:.6f}  z={z:.3f}  P={p:.8f}")
    print(f"   Direction: {'Negative (suppresses)' if deuce_coef < 0 else 'Positive (increases)'}")

    # Cut-point search
    cut, p_cut = max_selected_cutpoint(m['deuce_frequency'].values, y, min_group=20, middle_pct=0.8)
    print("\n📈 CUT-POINT:")
    if cut is not None:
        lo = m['deuce_frequency'] <= cut
        hi = m['deuce_frequency'] > cut
        lo_rate, hi_rate = m.loc[lo,'blowout_occurred'].mean(), m.loc[hi,'blowout_occurred'].mean()
        print(f"   Opt cut {cut:.4f}  P≈{p_cut:.6f}  rates: low={lo_rate:.4f}, high={hi_rate:.4f}")
    else:
        print("   Insufficient unique values for stable cut-point; skipping.")

    # Markov comparison
    base = 1 / (1 + np.exp(-m['skill_difference'].values * 3.0))
    base_ll = log_loss(y, base)
    mk = np.asarray([markov_with_deuce(sd, d) for sd, d in zip(m['skill_difference'].values, m['deuce_frequency'].values)])
    mk_ll = log_loss(y, mk)
    stat, p_lr = lr_stat_from_log_losses(len(y), base_ll, mk_ll, df_diff=1)

    print(f"\n📈 MARKOV COMPARISON:")
    print(f"   Base LL: {base_ll:.6f} → Markov LL: {mk_ll:.6f}  LR={stat:.4f}  P={p_lr:.8f}")

    # Viz + report
    _viz_rq3(m, y, mk, cut, out_dir, dpi)
    _export_rq3_report(out_dir, {
        "method1": {"coef": deuce_coef, "se": se, "z": z, "p": p,
                    "negative": (deuce_coef < 0), "significant": (p < alpha and deuce_coef < 0)},
        "method2": {"cut": cut, "p": p_cut, "significant": (cut is not None and p_cut < alpha)},
        "method3": {"base_ll": base_ll, "mk_ll": mk_ll, "lr_stat": stat, "lr_p": p_lr,
                    "significant": p_lr < alpha},
        "overall": any([(p < alpha and deuce_coef < 0), (cut is not None and p_cut < alpha), (p_lr < alpha)])
    })

    overall = any([(p < alpha and deuce_coef < 0), (cut is not None and p_cut < alpha), (p_lr < alpha)])
    log_message(f"RQ3 analysis complete: {'REJECT H0' if overall else 'FAIL TO REJECT H0'}", 'info')
    return {
        'overall_decision': overall,
        'summary': {'methods_significant': int(p < alpha and deuce_coef < 0) + int(cut is not None and p_cut < alpha) + int(p_lr < alpha),
                    'total_methods': 3}
    }

def _viz_rq3(m: pd.DataFrame, y, mk_probs, cut, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(2, 2, figsize=(16,12))
    fig.suptitle('RQ3: Deuce Frequency Effect on Blowout Odds', fontsize=16, y=0.95)

    bins = pd.cut(m['deuce_frequency'], bins=15, labels=False)
    agg = m.groupby(bins).agg({'blowout_occurred':['mean','count'],'deuce_frequency':'mean'})
    agg.columns = ['blowout_rate','count','deuce_mean']
    valid = agg['count'] >= 10
    axes[0,0].plot(agg.loc[valid,'deuce_mean'], agg.loc[valid,'blowout_rate'], 'o-')
    axes[0,0].set_xlabel('Deuce Frequency'); axes[0,0].set_ylabel('Blowout Rate')
    axes[0,0].set_title('Blowout Rate vs Deuce Frequency'); axes[0,0].grid(alpha=0.3)

    if cut is not None:
        axes[0,1].hist(m['deuce_frequency'], bins=30, alpha=0.7, edgecolor='black')
        axes[0,1].axvline(cut, color='r', ls='--', lw=3, label=f'Optimal Cut {cut:.3f}')
        axes[0,1].legend(); axes[0,1].set_title('Deuce Frequency Distribution')

    base = 1 / (1 + np.exp(-m['skill_difference'].values * 3.0))
    axes[1,0].scatter(base, mk_probs, s=12, alpha=0.5)
    axes[1,0].plot([0,1],[0,1],'r--', alpha=0.7)
    axes[1,0].set_xlabel('Base (Skill Only)'); axes[1,0].set_ylabel('Markov (Deuce)')
    axes[1,0].set_title('Model Prediction Comparison'); axes[1,0].grid(alpha=0.3)

    # Deuce effect by skill bins
    s_bins = pd.cut(m['skill_difference'], bins=5, labels=['VL','L','M','H','VH'])
    vals, labels = [], []
    for lab in s_bins.cat.categories:
        mask = (s_bins == lab)
        if mask.sum() > 20:
            vals.append(m.loc[mask, 'deuce_frequency'].corr(m.loc[mask, 'blowout_occurred'].astype(float)))
            labels.append(str(lab))
    axes[1,1].bar(labels, vals, alpha=0.7)
    axes[1,1].axhline(0, color='k', lw=0.7)
    axes[1,1].set_title('Deuce–Blowout Correlation by Skill Bin')

    fig.tight_layout()
    out_path = out_dir / 'rq3_deuce_effect_analysis.png'
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out_path}")

def _export_rq3_report(out_dir: Path, res: dict):
    out = out_dir / 'rq3_detailed_report.txt'
    with open(out, 'w') as f:
        f.write("="*100 + "\n")
        f.write("RQ3: DEUCE FREQUENCY SUPPRESSING BLOWOUT ODDS - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write("H0: Zero marginal effect; H1: Negative deuce effect on blowout probability\n\n")
        f.write("METHOD 1: Logit with deuce + controls\n")
        f.write(f"Coef={res['method1']['coef']:+.6f} ± {res['method1']['se']:.6f}  z={res['method1']['z']:.3f}  P={res['method1']['p']:.8f}\n")
        f.write("\nMETHOD 2: Maximally selected cut-point\n")
        if res['method2']['cut'] is not None:
            f.write(f"Cut={res['method2']['cut']:.6f}  P≈{res['method2']['p']:.6f}\n")
        else:
            f.write("No stable cut found.\n")
        f.write("\nMETHOD 3: Markov with deuce suppression\n")
        f.write(f"Base LL: {res['method3']['base_ll']:.6f}  Markov LL: {res['method3']['mk_ll']:.6f}  LR={res['method3']['lr_stat']:.4f}  P={res['method3']['lr_p']:.8f}\n")
        f.write("\nOVERALL DECISION: " + ("REJECT H0" if res['overall'] else "FAIL TO REJECT H0") + "\n")
        if res['overall']:
            f.write("Execution levers: add negative gates in deuce-heavy sets; reduce sizes under high deuce; integrate deuce metrics.\n")
    print(f"   ✅ Report exported: {out}")
