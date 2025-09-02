"""
RQ4–RQ6: Momentum Effects & Player Differences
----------------------------------------------
Production-ready implementations:

- RQ4: Micro-momentum streaks super-additivity
- RQ5: Player heterogeneity in dominance persistence
- RQ6: Earliest forecastable horizon (detection time)

All outputs are written to scoping_analysis/output/.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from ..statistical_methods.models import (
    fit_logistic_auto, add_streak_features
)
from ..statistical_methods.analysis import (
    runs_test, sprt_bernoulli, lr_stat_from_log_losses, ece_brier, bootstrap_metric_diff
)
from ..core.utils import Timer, log_message

# ------------------------------
# RQ4: Micro-momentum super-additivity
# ------------------------------
def analyze_rq4_micro_momentum(point_df: pd.DataFrame,
                               alpha: float,
                               out_dir: Path,
                               dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ4: MICRO-MOMENTUM STREAKS SUPER-ADDITIVITY")
    print("="*100)
    print("H0: Effect of streak length on next-point win prob is additive/linear")
    print("H1: Super-additive effect (nonlinear uplift when streak ≥ k)")
    print("-"*100)

    log_message("Starting RQ4: micro-momentum super-additivity", "info")

    df = point_df.copy()
    if 'match_id' not in df.columns:
        df['match_id'] = pd.NA
    if df['match_id'].isna().any():
        if {'year', 'tournament'}.issubset(df.columns):
            df['match_id'] = df['match_id'].fillna(
                df['year'].astype(str) + "-" + df['tournament'].astype(str)
            )
        else:
            raise KeyError("match_id missing and cannot be constructed from year and tournament")

    # ``add_streak_features`` drops grouping columns; preserve and restore them
    id_cols = df[['match_id', 'SetNo']].copy()

    # Prepare features
    with Timer("Engineer streak features"):
        df = add_streak_features(df)
        df[['match_id', 'SetNo']] = id_cols
        df = df.dropna(subset=['p1_wins_point','server_is_p1','point_in_set'])
        # Define next-point outcome y_t (same index)
        y = df['p1_wins_point'].astype(int).values

        # Key covariates
        df['streak_len'] = df['p1_streak_len'] - 1  # prior consecutive wins before current point
        df['streak_len'] = df['streak_len'].clip(lower=0)
        df['streak_ge3'] = (df['streak_len'] >= 3).astype(int)
        df['streak_ge4'] = (df['streak_len'] >= 4).astype(int)
        X = df[['server_is_p1','point_in_set','streak_len','streak_ge3','streak_ge4']].copy()

    # Fit additive vs super-additive models
    with Timer("Fit additive vs super-additive logits"):
        # Additive baseline: linear streak_len only
        Xa = X[['server_is_p1','point_in_set','streak_len']]
        pa, meta_a = fit_logistic_auto(Xa, pd.Series(y), use_torch_if_available=False)
        lla = log_loss(y, pa)

        # Super-additive: add threshold indicators
        Xs = X[['server_is_p1','point_in_set','streak_len','streak_ge3','streak_ge4']]
        ps, meta_s = fit_logistic_auto(Xs, pd.Series(y), use_torch_if_available=False)
        lls = log_loss(y, ps)

        stat, p = lr_stat_from_log_losses(len(y), lla, lls, df_diff=2)
        print(f"📈 LR test (additive vs super-additive): stat={stat:.2f}, p={p:.2f}")
        print("Coefficients (super-additive):")
        for k, v in meta_s['coef'].items():
            print(f"   {k:20s}: {v:+.2f}")

    # Runs test at set level (diagnostic of streakiness)
    with Timer("Runs test by set (diagnostics)"):
        grp = df.groupby(['match_id','SetNo'], observed=True)
        z_vals, p_vals = [], []
        for _, g in grp:
            z, p_run, _, _, _ = runs_test(g['p1_wins_point'].values)
            if np.isfinite(z):
                z_vals.append(z); p_vals.append(p_run)
        runs_reject_rate = float(np.mean(np.array(p_vals) < alpha))
        print(f"Runs-test reject rate (α={alpha:.2f}): {runs_reject_rate:.2f}")

    # SPRT detection of “hot run” (example: p0=0.5, p1=0.6)
    with Timer("SPRT hot-run detection (p0=0.5, p1=0.6)"):
        # Evaluate per set the earliest detection time
        det_times = []
        for (_, _), g in grp:
            x = g['p1_wins_point'].astype(int).values
            decision, t_star, _ = sprt_bernoulli(x, p0=0.5, p1=0.6, alpha=alpha, beta=0.2, max_n=None)
            if t_star is not None:
                det_times.append(t_star+1)  # convert to 1-based count
        if det_times:
            print(f"Median detection points among detected sets: {np.median(det_times):.2f}")
        else:
            print("No SPRT detections found under current thresholds.")

    # Visualization
    _viz_rq4(df, y, pa, ps, out_dir, dpi)

    # Report
    res = {
        "lr_stat": stat, "lr_p": p,
        "runs_reject_rate": runs_reject_rate,
        "super_additive": (p < alpha)
    }
    _export_rq4_report(out_dir, res, meta_s['coef'])
    log_message(f"RQ4 complete: {'REJECT H0' if p < alpha else 'FAIL TO REJECT H0'}", "info")
    return {
        'overall_decision': (p < alpha),
        'summary': {'methods_significant': int(p < alpha), 'total_methods': 1}
    }

def _viz_rq4(df: pd.DataFrame, y, pa, ps, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(2, 2, figsize=(16,12))
    fig.suptitle("RQ4: Micro-momentum Super-Additivity", fontsize=16, y=0.95)

    # Empirical next-point win prob vs streak_len

    bins = pd.cut(df['streak_len'],
                  bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 10],
                  labels=['0', '1', '2', '3', '4+'])
    g = df.groupby(bins, observed=True)['p1_wins_point'].mean()

    # Align predictions to DataFrame index and aggregate safely
    pa_s = pd.Series(pa, index=df.index)
    ps_s = pd.Series(ps, index=df.index)
    pa_bin = pa_s.groupby(bins, observed=True).mean()
    ps_bin = ps_s.groupby(bins, observed=True).mean()

    axes[0, 1].plot(g.index.astype(str), pa_bin.values, 'o-', label='Additive')
    axes[0, 1].plot(g.index.astype(str), ps_bin.values, 's-', label='Super-additive')
    axes[0,1].plot(g.index.astype(str), g.values, 'k--', label='Empirical')
    axes[0,1].set_title("Model vs Empirical by Streak Bin"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

    # Residual by streak_len
    res_add = y - pa
    res_sup = y - ps
    axes[1,0].scatter(df['streak_len'], res_add, s=4, alpha=0.25, label='Additive')
    axes[1,0].scatter(df['streak_len'], res_sup, s=4, alpha=0.25, label='Super-additive')
    axes[1,0].axhline(0, color='k', lw=0.8); axes[1,0].legend()
    axes[1,0].set_title("Residuals vs Streak Length"); axes[1,0].grid(alpha=0.3)

    # Histogram of streak lengths
    axes[1,1].hist(df['streak_len'], bins=20, alpha=0.75, edgecolor='black')
    axes[1,1].set_title("Distribution of P1 Streak Lengths")
    axes[1,1].set_xlabel("Streak length"); axes[1,1].set_ylabel("Count")

    fig.tight_layout()
    out = out_dir / "rq4_micro_momentum.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out}")

def _export_rq4_report(out_dir: Path, res: dict, coefs: dict):
    out = out_dir / "rq4_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ4: MICRO-MOMENTUM STREAKS SUPER-ADDITIVITY - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"LR(additive vs super-additive): stat={res['lr_stat']:.2f}  p={res['lr_p']:.2f}\n")
        f.write(f"Runs-test reject rate (α):      {res['runs_reject_rate']:.2f}\n\n")
        f.write("Super-additive model coefficients:\n")
        for k, v in coefs.items():
            f.write(f"  {k}: {v:+.2f}\n")
        f.write("\nOVERALL: " + ("REJECT H0" if res['super_additive'] else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")

# ------------------------------
# RQ5: Player heterogeneity in dominance persistence
# ------------------------------
def analyze_rq5_player_heterogeneity(point_df: pd.DataFrame,
                                     alpha: float,
                                     out_dir: Path,
                                     dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ5: PLAYER HETEROGENEITY IN DOMINANCE PERSISTENCE")
    print("="*100)
    print("H0: No between-player heterogeneity beyond sampling noise")
    print("H1: Between-player variance in persistence exceeds binomial sampling noise")
    print("-"*100)

    log_message("Starting RQ5: player heterogeneity in persistence", "info")

    # Attempt to find names; otherwise optionally fall back
    name_cols = [c for c in point_df.columns if c.lower() in ("p1name","p2name","player1","player2","p1","p2")]
    if not any(c.lower() in ("p1name","p2name") for c in name_cols):
        print("⚠️  Player name columns not found; RQ5 will fall back to per-match pseudo-IDs (less informative).")

    df = point_df.copy()
    # Create long-form player-id rows: one row per observation for the “focal player”
    # For P1 as focal:
    a = df[['match_id','SetNo','PointNumber','p1_wins_point']].copy()
    a = a.rename(columns={'p1_wins_point':'focal_wins'})
    a['focal'] = 'P1'
    # For P2 as focal:
    b = df[['match_id','SetNo','PointNumber','p1_wins_point']].copy()
    b['focal_wins'] = 1 - b['p1_wins_point'].astype(int)
    b = b[['match_id','SetNo','PointNumber','focal_wins']]; b['focal'] = 'P2'

    long = pd.concat([a,b], ignore_index=True)
    long = long.sort_values(['match_id','SetNo','PointNumber']).reset_index(drop=True)
    long['prev_win'] = long.groupby(['match_id','SetNo','focal'], observed=True)['focal_wins'].shift(1)
    long = long.dropna(subset=['prev_win'])
    long['prev_win'] = long['prev_win'].astype(int)

    # Per “player” persistence: P(win next | prev_win=1) - P(win next | prev_win=0)
    # Map focal to names if available (else use focal + match_id, then aggregate)
    if 'P1Name' in df.columns and 'P2Name' in df.columns:
        # map match_id + focal -> player name
        # We approximate by taking the first name per match/focal
        names = []
        for fid, g in df.groupby('match_id', observed=True):
            p1n = g.get('P1Name').dropna().astype(str).head(1)
            p2n = g.get('P2Name').dropna().astype(str).head(1)
            names.append((fid, p1n.iloc[0] if len(p1n)>0 else 'P1', p2n.iloc[0] if len(p2n)>0 else 'P2'))
        map_rows = []
        for fid, p1n, p2n in names:
            map_rows.append({'match_id':fid, 'focal':'P1', 'player_id':p1n})
            map_rows.append({'match_id':fid, 'focal':'P2', 'player_id':p2n})
        mapping = pd.DataFrame(map_rows)
        long = long.merge(mapping, on=['match_id','focal'], how='left')
        long['player_id'] = long['player_id'].fillna(long['focal'] + ":" + long['match_id'])
    else:
        long['player_id'] = long['focal'] + ":" + long['match_id']  # fallback: per-match pseudo id

    # Compute per-player counts
    grp = long.groupby('player_id', observed=True)
    p_win_given_prev1 = grp.apply(lambda g: np.mean(g.loc[g['prev_win']==1, 'focal_wins']) if (g['prev_win']==1).any() else np.nan)
    p_win_given_prev0 = grp.apply(lambda g: np.mean(g.loc[g['prev_win']==0, 'focal_wins']) if (g['prev_win']==0).any() else np.nan)
    pers = pd.DataFrame({
        'p_win_prev1': p_win_given_prev1,
        'p_win_prev0': p_win_given_prev0
    }).dropna()
    pers['persistence'] = pers['p_win_prev1'] - pers['p_win_prev0']

    # Empirical Bayes shrinkage via Gaussian EB on the difference (centered)
    mu_hat = pers['persistence'].mean()
    s2 = pers['persistence'].var(ddof=1)
    # Approximate per-player sampling variance of difference using binomial approximations
    # var( p1 - p0 ) ≈ p1(1-p1)/n1 + p0(1-p0)/n0
    n1 = grp.apply(lambda g: int((g['prev_win']==1).sum()))
    n0 = grp.apply(lambda g: int((g['prev_win']==0).sum()))
    var_samp = (pers['p_win_prev1']*(1-pers['p_win_prev1'])/n1[pers.index].replace(0,np.nan) +
                pers['p_win_prev0']*(1-pers['p_win_prev0'])/n0[pers.index].replace(0,np.nan)).fillna(np.inf)
    tau2 = max(1e-8, s2 - np.nanmean(var_samp))  # EB estimate of between-player variance (non-negative)
    weight = tau2 / (tau2 + var_samp.replace(0,np.inf))
    pers['eb_persistence'] = (1 - weight) * mu_hat + weight * pers['persistence']

    # Test heterogeneity: is tau2 > 0 significantly?
    # Simple bootstrap over players
    rng = np.random.default_rng(42)
    B = 1000
    tau2_bs = np.empty(B)
    vals = pers['persistence'].values
    for b in range(B):
        samp = rng.choice(vals, size=len(vals), replace=True)
        s2b = np.var(samp, ddof=1)
        tau2_bs[b] = max(0.0, s2b - np.nanmean(var_samp))
    p_tau = np.mean(tau2_bs <= 1e-8)  # one-sided: probability tau2<=0 under bootstrap
    hetero_sig = (p_tau < alpha)

    # Visualization
    _viz_rq5(pers, out_dir, dpi)

    # Report
    _export_rq5_report(out_dir, {
        'players': len(pers),
        'mu_hat': mu_hat, 'tau2': tau2, 'p_tau': float(p_tau),
        'heterogeneity_significant': hetero_sig
    })
    log_message(f"RQ5 complete: {'REJECT H0' if hetero_sig else 'FAIL TO REJECT H0'}", "info")
    return {
        'overall_decision': hetero_sig,
        'summary': {'methods_significant': int(hetero_sig), 'total_methods': 1}
    }

def _viz_rq5(pers: pd.DataFrame, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    fig.suptitle("RQ5: Player Persistence Heterogeneity", fontsize=16, y=0.98)

    axes[0].hist(pers['persistence'], bins=30, alpha=0.8, edgecolor='black')
    axes[0].set_title("Raw Persistence (p(win|prev=1) - p(win|prev=0))")

    axes[1].scatter(pers['persistence'], pers['eb_persistence'], alpha=0.5, s=12)
    lo = min(pers['persistence'].min(), pers['eb_persistence'].min())
    hi = max(pers['persistence'].max(), pers['eb_persistence'].max())
    axes[1].plot([lo,hi],[lo,hi],'r--', alpha=0.7)
    axes[1].set_xlabel("Raw"); axes[1].set_ylabel("EB-shrunk")
    axes[1].set_title("Shrinkage toward global mean")

    fig.tight_layout()
    out = out_dir / "rq5_player_heterogeneity.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out}")

def _export_rq5_report(out_dir: Path, res: dict):
    out = out_dir / "rq5_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ5: PLAYER HETEROGENEITY IN DOMINANCE PERSISTENCE - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"Players evaluated: {res['players']}\n")
        f.write(f"Global mean persistence μ̂: {res['mu_hat']:+.2f}\n")
        f.write(f"Between-player variance τ²: {res['tau2']:.2f}\n")
        f.write(f"Bootstrap p(τ²≤0): {res['p_tau']:.2f}\n")
        f.write("OVERALL: " + ("REJECT H0 (heterogeneity present)" if res['heterogeneity_significant'] else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")

# ------------------------------
# RQ6: Earliest forecastable horizon (detection time)
# ------------------------------
def analyze_rq6_detection_time(point_df: pd.DataFrame,
                               match_stats: pd.DataFrame,
                               alpha: float,
                               out_dir: Path,
                               dpi: int) -> dict:
    print("\n" + "="*100)
    print("RQ6: EARLIEST FORECASTABLE HORIZON (DETECTION TIME)")
    print("="*100)
    print("H0: No early detection time provides predictive signal for blowouts")
    print("H1: There exists an early horizon t* where SPRT/CUSUM detects predictive change")
    print("-"*100)

    log_message("Starting RQ6: earliest forecastable horizon", "info")

    # Per set: choose a baseline p0 using match-level skill; p1 = p0 + δ (bounded)
    df = point_df.copy()
    df = df.sort_values(['match_id','SetNo','PointNumber'])

    # Build mapping from match_id -> p0
    skill = match_stats.set_index('match_id')['p1_overall_point_pct'].to_dict()
    df['p0'] = df['match_id'].map(skill).fillna(0.5).clip(0.4, 0.6)
    # For robustness set alternative p1 = p0 + 0.08 (capped)
    df['p1_alt'] = (df['p0'] + 0.08).clip(0.05, 0.95)

    # Compute detection time per (match_id, SetNo)
    det = []
    grp = df.groupby(['match_id','SetNo'], observed=True)
    for (mid, setno), g in grp:
        x = g['p1_wins_point'].astype(int).values
        p0 = float(g['p0'].iloc[0]); p1 = float(g['p1_alt'].iloc[0])
        decision, t_star, _ = sprt_bernoulli(x, p0=p0, p1=p1, alpha=alpha, beta=0.2, max_n=None)
        det.append({'match_id': mid, 'SetNo': int(setno), 'decision': int(decision), 't_star': None if t_star is None else int(t_star+1)})

    det = pd.DataFrame(det)
    # Aggregate to match-level: earliest set detection
    det_match = det.dropna(subset=['t_star']).groupby('match_id', observed=True)['t_star'].min().rename('earliest_t_star').reset_index()
    m = match_stats.merge(det_match, on='match_id', how='left')

    # Evaluate if early detection associates with blowouts
    y = m['blowout_occurred'].astype(int).values
    has_detection = (~m['earliest_t_star'].isna()).astype(int).values
    # Simple logistic: blowout ~ has_detection + earliest_t_star (smaller is stronger)
    inv_t = np.where(m['earliest_t_star'] > 0,
                     1.0 / m['earliest_t_star'],
                     0.0)
    inv_t = np.nan_to_num(inv_t, nan=0.0, posinf=0.0, neginf=0.0)
    X = pd.DataFrame({'has_detection': has_detection, 'inv_t': inv_t})
    clf = LogisticRegression(random_state=42, max_iter=500)
    clf.fit(X, y)
    p_pred = clf.predict_proba(X)[:,1]
    ll = log_loss(y, p_pred)

    # Compare to baseline (skill only)
    X0 = m[['skill_difference']].copy()
    clf0 = LogisticRegression(random_state=42, max_iter=500)
    clf0.fit(X0, y)
    p0 = clf0.predict_proba(X0)[:,1]
    ll0 = log_loss(y, p0)
    stat, p = lr_stat_from_log_losses(len(y), ll0, ll, df_diff=2)
    print(f"📈 LR(skill vs detection-augmented): stat={stat:.2f}, p={p:.2f}")

    # Detection time distribution
    med_t = float(m['earliest_t_star'].median()) if m['earliest_t_star'].notna().any() else float('nan')
    print(
        "Median earliest detection time (points since set start): "
        + (f"{med_t:.2f}" if np.isfinite(med_t) else "n/a")
    )

    # Visualization
    _viz_rq6(m, out_dir, dpi)

    # Report
    _export_rq6_report(out_dir, {
        'lr_stat': stat, 'lr_p': p,
        'median_t_star': med_t,
        'n_with_detection': int((~m['earliest_t_star'].isna()).sum())
    })
    sig = (p < alpha)
    log_message(f"RQ6 complete: {'REJECT H0' if sig else 'FAIL TO REJECT H0'}", "info")
    return {
        'overall_decision': sig,
        'summary': {'methods_significant': int(sig), 'total_methods': 1}
    }

def _viz_rq6(m: pd.DataFrame, out_dir: Path, dpi: int):
    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    fig.suptitle("RQ6: Earliest Forecastable Horizon", fontsize=16, y=0.98)

    # Histogram of earliest detection times
    xs = m['earliest_t_star'].dropna().values
    axes[0].hist(xs, bins=25, alpha=0.8, edgecolor='black')
    axes[0].set_title("Distribution of earliest t* (points)")

    # Blowout rate by detection presence
    grp = m.assign(has_det = (~m['earliest_t_star'].isna()).astype(int)).groupby('has_det')['blowout_occurred'].mean()
    axes[1].bar(['No detection','Detection'], grp.values, alpha=0.8)
    axes[1].set_title("Blowout rate by detection presence")
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    out = out_dir / "rq6_detection_time.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Visualization exported: {out}")

def _export_rq6_report(out_dir: Path, res: dict):
    out = out_dir / "rq6_detailed_report.txt"
    with open(out, "w") as f:
        f.write("="*100 + "\n")
        f.write("RQ6: EARLIEST FORECASTABLE HORIZON - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"LR(skill vs detection-augmented): stat={res['lr_stat']:.2f}  p={res['lr_p']:.2f}\n")
        f.write(f"Median earliest t*: {res['median_t_star']:.2f}\n")
        f.write(f"Matches with detection: {res['n_with_detection']}\n")
        f.write("OVERALL: " + ("REJECT H0" if res['lr_p']<0.01 else "FAIL TO REJECT H0") + "\n")
    print(f"   ✅ Report exported: {out}")
