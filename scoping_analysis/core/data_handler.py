"""
Data discovery, loading, canonicalization, preprocessing, and feature assembly.
"""

from __future__ import annotations
from pathlib import Path, PurePath
import pandas as pd
import numpy as np
import csv
import os
import re
import unicodedata
from .utils import Timer, log_message, df_to_decimal_str

APOSTROPHE_VARIANTS = ["'", "’", "ʼ"]

def _uvariants(s: str) -> list[str]:
    outs = set()
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        t = unicodedata.normalize(form, s)
        outs.add(t)
        for a in APOSTROPHE_VARIANTS:
            for b in APOSTROPHE_VARIANTS:
                outs.add(unicodedata.normalize(form, t.replace(a, b)))
    return list(outs)

def discover_point_files(base_dir: str | Path) -> list[str]:
    """Recursively find *-points.csv or *_points.csv under base_dir with robust Unicode handling."""
    base_dir = str(base_dir)
    candidates: list[str] = []
    for v in _uvariants(base_dir):
        p = Path(v).expanduser()
        if p.exists():
            for pat in ("*-points.csv", "*_points.csv"):
                candidates.extend([str(q) for q in p.rglob(pat)])
    # de-dupe preserving order
    out, seen = [], set()
    for x in candidates:
        if x not in seen:
            out.append(x); seen.add(x)
    print(f"🔎 Discovered {len(out)} files under {base_dir}")
    return out

def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common header variants to canonical names expected by downstream code."""
    def _norm(s: str) -> str:
        return re.sub(r'[^a-z0-9]+', '', str(s).lower())

    _CANON = {
        'match': 'match_id', 'matchid': 'match_id',
        'setno': 'SetNo', 'set': 'SetNo',
        'gameno': 'GameNo', 'game': 'GameNo',
        'pointnumber': 'PointNumber', 'pointno': 'PointNumber', 'point': 'PointNumber',
        'pointserver': 'PointServer', 'server': 'PointServer',
        'pointwinner': 'PointWinner', 'winner': 'PointWinner',
        'p1gameswon': 'P1GamesWon',
        'p2gameswon': 'P2GamesWon',
        'rally': 'Rally', 'rallylength': 'Rally',
        'p1breakpoint': 'P1BreakPoint', 'p2breakpoint': 'P2BreakPoint',
        'p1pointswon': 'P1PointsWon', 'p2pointswon': 'P2PointsWon',
    }
    mapping = {}
    for c in df.columns:
        key = _norm(c)
        if key in _CANON:
            mapping[c] = _CANON[key]
    return df.rename(columns=mapping)

def _get_surface(tournament: str, surface_map: dict[str, str]) -> str:
    return surface_map.get(tournament, 'Hard')

def load_tennis_data(data_files: list[str], surface_map: dict[str, str]) -> pd.DataFrame:
    """Load and union multiple CSVs, robust delimiter sniffing, plus metadata columns."""
    print("\n🔄 LOADING TENNIS DATASET FROM FILES")
    print("-" * 50)

    frames = []
    ok_files, total_points = 0, 0

    for fp in data_files:
        try:
            fname = PurePath(fp).name.lower()
            m = re.match(r"^(?P<year>\d{4})[-_](?P<tourn>[a-z]+)[-_].*points\.csv$", fname)
            if not m:
                # fallback: infer from parents
                parts = [p.lower() for p in PurePath(fp).parts]
                tourn_map = {
                    "ausopen":"ausopen","australianopen":"ausopen",
                    "rolandgarros":"frenchopen","frenchopen":"frenchopen",
                    "wimbledon":"wimbledon",
                    "usopen":"usopen","uso":"usopen"
                }
                t_guess, y_guess = None, None
                for part in parts:
                    for k, v in tourn_map.items():
                        if k in part:
                            t_guess = v; break
                    if t_guess: break
                for part in parts:
                    y = re.search(r"(19|20)\d{2}", part)
                    if y: y_guess = y.group(0); break
                if not (t_guess and y_guess):
                    raise ValueError(f"Cannot parse tournament/year from path: {fp}")
                year, tournament = y_guess, t_guess
            else:
                year = m.group("year")
                t_raw = m.group("tourn")
                tournament = {
                    "ausopen":"ausopen","australianopen":"ausopen",
                    "frenchopen":"frenchopen","rolandgarros":"frenchopen",
                    "wimbledon":"wimbledon",
                    "usopen":"usopen","uso":"usopen",
                }.get(t_raw, t_raw)

            print(f"Loading {year} {tournament}... ", end="")
            with open(fp, 'rb') as fh:
                sample = fh.read(4096)
            try:
                dialect = csv.Sniffer().sniff(sample.decode('utf-8', errors='ignore'))
                sep = dialect.delimiter
            except Exception:
                sep = ','

            df = pd.read_csv(fp, sep=sep, low_memory=False)
            df = df.rename(columns={"P1Gameswon": "P1GamesWon", "P2Gameswon": "P2GamesWon"})
            df = _canonicalize_columns(df)

            if 'match_id' not in df.columns:
                if {'SetNo','GameNo','PointNumber'}.issubset(df.columns):
                    df['match_id'] = f"{year}-{tournament}"
                else:
                    raise KeyError("No 'match_id' (or mappable equivalent) in file.")

            df['year'] = int(year)
            df['tournament'] = tournament
            df['surface'] = _get_surface(tournament, surface_map)

            frames.append(df)
            ok_files += 1
            total_points += len(df)
            print(f"✅ {len(df):,} points")

        except Exception as e:
            print(f"❌ Error loading {fp}: {e}")
            log_message(f"Error loading {fp}: {e}", 'error')

    if not frames:
        raise ValueError("No data files could be loaded successfully!")

    raw = pd.concat(frames, ignore_index=True)
    print(f"\n✅ DATA LOADING COMPLETE!")
    print(f"   - Files loaded: {ok_files}/{len(data_files)}")
    print(f"   - Total points: {total_points:,}")
    if 'match_id' in raw.columns:
        print(f"   - Unique matches: {raw['match_id'].nunique():,}")
    print(f"   - Years covered: {sorted(raw['year'].unique())}")
    print(f"   - Tournaments: {sorted(raw['tournament'].unique())}")
    return raw

def preprocess_point_level(raw: pd.DataFrame) -> pd.DataFrame:
    """Casts, guards, and point-level features."""
    print("\n🔄 PREPROCESSING TENNIS DATA")
    print("--------------------------------------------------")
    df = raw.copy()

    # Ensure required columns exist
    required = ['match_id','SetNo','GameNo','PointNumber','PointWinner','PointServer',
                'P1GamesWon','P2GamesWon']
    for col in required:
        if col not in df.columns:
            df[col] = pd.NA

    # Optional columns
    for opt in ['Rally','P1BreakPoint','P2BreakPoint','P1Momentum','P2Momentum','Speed_KMH',
                'P1PointsWon','P2PointsWon']:
        if opt not in df.columns:
            df[opt] = pd.NA

    # Ensure match_id exists; derive from year+tournament if missing
    if df['match_id'].isna().any():
        if {'year', 'tournament'}.issubset(df.columns):
            df['match_id'] = df['match_id'].fillna(
                df['year'].astype(str) + "-" + df['tournament'].astype(str)
            )
        else:
            raise KeyError("match_id missing and cannot be constructed from year and tournament")

    # Drop obvious non-point markers if present
    if 'PointWinner' in df.columns:
        df = df[~df['PointWinner'].isin(['0X','0Y'])]

    # Numeric casts
    numeric_cols = ['SetNo', 'P1GamesWon', 'P2GamesWon', 'GameNo', 'PointNumber',
                    'PointWinner', 'PointServer', 'Speed_KMH', 'Rally',
                    'P1Momentum', 'P2Momentum', 'P1PointsWon', 'P2PointsWon']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Derived indices
    df['point_in_set'] = df.groupby(['match_id', 'SetNo'], observed=True).cumcount() + 1
    df['game_in_set'] = df['GameNo']
    df['server_is_p1'] = (df['PointServer'] == 1).astype(int)
    df['p1_wins_point'] = (df['PointWinner'] == 1).astype(int)

    # Rolling momentum (window=5)
    with Timer("Running momentum (k=5)"):
        df['p1_recent_points'] = df.groupby(['match_id', 'SetNo'], observed=True)['p1_wins_point']\
                                   .transform(lambda x: x.rolling(window=5, min_periods=1).mean())

    # Break-point / early-game flags
    df['is_break_point'] = (
        (pd.to_numeric(df['P1BreakPoint'], errors='coerce').fillna(0) == 1) |
        (pd.to_numeric(df['P2BreakPoint'], errors='coerce').fillna(0) == 1)
    ).astype(int)
    df['is_early_game'] = (df['game_in_set'] <= 3).astype(int)

    print(f"✅ PREPROCESSING COMPLETE!")
    print(f"   - Points after cleaning: {len(df):,}")
    return df

def compute_match_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Set/game aggregates, deuce share, blowout flags, early-phase features."""
    from .utils import _now, _mem

    with Timer("Compute game sizes and deuce flags"):
        g = df.groupby(['match_id', 'SetNo', 'GameNo'], observed=True)
        game_sizes = g.size().rename("points_in_game")
        deuce_flag = (game_sizes > 8).rename("deuce_game_flag")

        game_level = game_sizes.reset_index()
        deuce_level = deuce_flag.reset_index()

        games_per_match = game_level.groupby('match_id', observed=True)['GameNo'].nunique()
        deuce_per_match = deuce_level.groupby('match_id', observed=True)['deuce_game_flag'].mean()

    with Timer("Set scores and blowout"):
        for c in ['P1GamesWon', 'P2GamesWon']:
            df[c] = pd.to_numeric(df.get(c), errors='coerce')

        set_scores = (df.groupby(['match_id', 'SetNo'], observed=True)[['P1GamesWon','P2GamesWon']]
                        .max().dropna(how='any').astype(int).reset_index())
        p1, p2 = set_scores['P1GamesWon'], set_scores['P2GamesWon']
        completed = (((p1 >= 6) | (p2 >= 6)) & ((abs(p1 - p2) >= 2) | (p1 == 7) | (p2 == 7)))
        set_scores = set_scores.loc[completed].copy()

        set_scores['blowout_set'] = (
            ((set_scores.P1GamesWon == 6) & (set_scores.P2GamesWon.isin([0, 1]))) |
            ((set_scores.P2GamesWon == 6) & (set_scores.P1GamesWon.isin([0, 1])))
        ).astype(int)

        blowout_per_match = (set_scores.groupby('match_id', observed=True)['blowout_set']
                             .max().reindex(df['match_id'].unique(), fill_value=0))

        print(f"   [Diag] Completed sets: {len(set_scores):,}")
        print(f"   [Diag] Blowout sets:   {int(set_scores['blowout_set'].sum()):,}")
        print(f"   [Diag] Matches w/ blowout: {int(blowout_per_match.sum()):,}")

    with Timer("Early-phase aggregates (G1–G3)"):
        early = df[df['game_in_set'] <= 3].copy()
        p1_win = pd.to_numeric(early['p1_wins_point'], errors='coerce')
        p1_mom = pd.to_numeric(early['P1Momentum'], errors='coerce')
        brk = pd.to_numeric(early['is_break_point'], errors='coerce')

        early_grp = early.assign(
            p1_wins_point_num=p1_win,
            P1Momentum_num=p1_mom,
            is_break_point_num=brk
        ).groupby('match_id', observed=True)

        p1_early_point_pct = early_grp['p1_wins_point_num'].mean().fillna(0.5)
        early_breaks = early_grp['is_break_point_num'].sum().fillna(0)
        early_momentum_p1 = early_grp['P1Momentum_num'].mean().fillna(0)

    with Timer("Assemble match_stats"):
        m = df.groupby('match_id', observed=True)
        total_points = m.size().rename("total_points")
        total_sets = m['SetNo'].nunique().rename("total_sets")
        total_games = games_per_match.rename("total_games")
        p1_overall_point_pct = m['p1_wins_point'].mean().rename('p1_overall_point_pct')
        years = m['year'].first()
        tourn = m['tournament'].first()
        surf = m['surface'].first()

        match_stats = pd.concat([
            years.rename('year'),
            tourn.rename('tournament'),
            surf.rename('surface'),
            total_points, total_sets, total_games,
            p1_overall_point_pct,
            games_per_match.rename("games_counted"),
            deuce_per_match.rename("deuce_frequency"),
            blowout_per_match.rename("blowout_occurred").astype(bool),
            p1_early_point_pct.rename("p1_early_point_pct"),
            early_breaks.rename("early_breaks"),
            early_momentum_p1.rename("early_momentum_p1"),
        ], axis=1).reset_index()

        match_stats['skill_difference'] = match_stats['p1_overall_point_pct'] - 0.5

        print("\n[Preview] Match stats head:")
        print(df_to_decimal_str(match_stats.head(5)).to_string(index=False))
        print("\n[Summary] Blowout rate and deuce freq:")
        print(pd.DataFrame({
            "blowout_rate": [match_stats['blowout_occurred'].mean()],
            "mean_deuce_freq": [match_stats['deuce_frequency'].mean()],
            "median_deuce_freq": [match_stats['deuce_frequency'].median()]
        }).round(2).to_string(index=False))

    return match_stats

def compute_early_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized early signals for RQ2."""
    print("   Calculating early-game signals from point-level data...")
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=[
            'match_id', 'first_point_control', 'quick_hold_rate',
            'unreturned_serve_rate', 'early_break_points'
        ])

    early = df[df['GameNo'] <= 3].copy()
    early_sorted = early.sort_values(['match_id', 'SetNo', 'GameNo', 'PointNumber'])
    first_pts = early_sorted.groupby(['match_id', 'SetNo', 'GameNo'], observed=True).head(1)
    fp_by_match = first_pts.groupby('match_id', observed=True)['p1_wins_point'].mean() \
        .rename('first_point_control')

    gl_early = early.groupby(['match_id', 'SetNo', 'GameNo'], observed=True).size().rename('points_in_game')
    qh_by_match = (gl_early <= 6).groupby('match_id', observed=True).mean().rename('quick_hold_rate')

    server_won = ((early['server_is_p1'] == 1) & (early['p1_wins_point'] == 1)) | \
                 ((early['server_is_p1'] == 0) & (early['p1_wins_point'] == 0))
    short = pd.to_numeric(early['Rally'], errors='coerce') <= 2
    urs_rate = ( (short & server_won).groupby(early['match_id'], observed=True).sum(min_count=1) /
                 early.groupby('match_id', observed=True).size() ).fillna(0.6).rename('unreturned_serve_rate')

    # Early "break" proxy from last point of each early game
    game_last = early_sorted.groupby(['match_id', 'SetNo', 'GameNo'], observed=True).tail(1).copy()
    server_is_p1_last = (pd.to_numeric(game_last['server_is_p1'], errors='coerce') == 1)
    p1_won_point_last = (pd.to_numeric(game_last['p1_wins_point'], errors='coerce') == 1)

    p1_break = ((~server_is_p1_last) & p1_won_point_last).astype(int)
    p2_break = (server_is_p1_last & (~p1_won_point_last)).astype(int)

    early_breaks_proxy = (p1_break + p2_break).groupby(game_last['match_id'], observed=True).sum() \
                         .rename('early_break_points').astype(int)

    out = pd.concat([fp_by_match, qh_by_match, urs_rate, early_breaks_proxy], axis=1).reset_index()
    out['early_break_points'] = out['early_break_points'].fillna(0).astype(int)

    print(f"   [Diag] Matches with ≥1 early break (proxy): {(out['early_break_points'] > 0).sum():,} / {len(out):,}")
    print("   [Preview] Early-signal head:")
    print(df_to_decimal_str(out.head(5)).to_string(index=False))
    print("   [Summary] Non-null coverage per column:")
    print(out.notna().mean().round(2).to_string())

    print(f"   ✅ Calculated early signals for {len(out):,} matches")
    return out
