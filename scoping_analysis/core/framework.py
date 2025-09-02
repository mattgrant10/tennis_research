"""
Top-level orchestration framework for RQ1–RQ10 pipeline.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from .utils import setup_logging, log_message, Timer, consolidate_outputs_to_pdf
from .data_handler import discover_point_files, load_tennis_data, preprocess_point_level, compute_match_statistics
from ..research_questions.rq1_rq3 import analyze_rq1, analyze_rq2, analyze_rq3
from ..research_questions.rq4_rq6 import analyze_rq4_micro_momentum, analyze_rq5_player_heterogeneity, analyze_rq6_detection_time
from ..research_questions.rq7_rq10 import analyze_rq7_surface_dependence, analyze_rq8_h2h_asymmetries, analyze_rq9_market_adjustment, analyze_rq10_signals_vs_iid

@dataclass
class TennisAnalyticsFramework:
    cfg: "Settings"

    def run(self, data_files: list[str] | None = None, rq_blocks: tuple[str, ...] = ("rq1_3","rq4_6","rq7_10")):
        print("\n" + "="*100)
        print("TENNIS ANALYTICS: COMPREHENSIVE ANALYSIS EXECUTION (RQ1–RQ10)")
        print("="*100)
        print("Implementing hypothesis-driven analysis with robust statistical methods")
        print("-"*100)

        setup_logging(str(self.cfg.output_dir / "tennis_analytics.log"))

        if data_files is None:
            if self.cfg.base_dir is None:
                raise ValueError("No BASE_DIR specified. Provide via config or CLI.")
            data_files = discover_point_files(self.cfg.base_dir)

        results: dict = {}

        with Timer("Load data"):
            raw = load_tennis_data(data_files, surface_map=self.cfg.surface_map)

        with Timer("Preprocess data"):
            point_df = preprocess_point_level(raw)
            match_stats = compute_match_statistics(point_df)

        # NEW: head/tail by Slam with 2-sig-fig tabulate
        slam_samples = self._display_grand_slams(point_df, n=5)

        # Split info for reference
        test_mask = match_stats['year'].isin(self.cfg.test_years)
        test_matches = match_stats[test_mask].copy()
        train_val = match_stats[~test_mask].copy()
        print(f"🎯 Final test set: {len(test_matches)} matches (years={sorted(set(self.cfg.test_years))})")
        print(f"📊 Train/validation: {len(train_val)} matches")

        # ---------- RQ1–RQ3 ----------
        if "rq1_3" in rq_blocks:
            with Timer("RQ1: Point-level drift"):
                results['RQ1'] = analyze_rq1(
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    use_torch_if_available=self.cfg.use_torch_if_available,
                    max_points_sample=self.cfg.max_points_rq1_sample,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ2: Early signals"):
                results['RQ2'] = analyze_rq2(
                    match_stats=match_stats,
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ3: Deuce effect"):
                results['RQ3'] = analyze_rq3(
                    match_stats=match_stats,
                    alpha=self.cfg.alpha,
                    n_bootstrap=self.cfg.n_bootstrap,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )

        # ---------- RQ4–RQ6 ----------
        if "rq4_6" in rq_blocks:
            with Timer("RQ4: Micro-momentum super-additivity"):
                results['RQ4'] = analyze_rq4_micro_momentum(
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ5: Player heterogeneity"):
                results['RQ5'] = analyze_rq5_player_heterogeneity(
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ6: Earliest forecastable horizon"):
                results['RQ6'] = analyze_rq6_detection_time(
                    point_df=point_df,
                    match_stats=match_stats,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )

        # ---------- RQ7–RQ10 ----------
        if "rq7_10" in rq_blocks:
            with Timer("RQ7: Surface dependence"):
                results['RQ7'] = analyze_rq7_surface_dependence(
                    match_stats=match_stats,
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ8: H2H asymmetries"):
                results['RQ8'] = analyze_rq8_h2h_asymmetries(
                    match_stats=match_stats,
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ9: Market adjustment"):
                results['RQ9'] = analyze_rq9_market_adjustment(
                    match_stats=match_stats,
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )
            with Timer("RQ10: Signals vs IID"):
                results['RQ10'] = analyze_rq10_signals_vs_iid(
                    match_stats=match_stats,
                    point_df=point_df,
                    alpha=self.cfg.alpha,
                    out_dir=self.cfg.output_dir,
                    dpi=self.cfg.dpi
                )

        # Master summary
        self._export_master_summary(point_df, match_stats, results)

        print("\nANALYSIS COMPLETE!")
        pdf_path = self.cfg.run_dir / "analysis_outputs.pdf"
        consolidate_outputs_to_pdf(self.cfg.output_dir, pdf_path)
        print("Reports and figures written to:", self.cfg.run_dir)
        print("Consolidated PDF:", pdf_path)
        # Return slam_samples as well (head/tail DF per Slam)
        return results, slam_samples

    def _display_grand_slams(self, point_df: pd.DataFrame, n: int = 5) -> dict:
        """Render head & tail for each Grand Slam (2 decimal places), also save to Markdown."""
        from .utils import render_head_tail
        mapping = {
            "ausopen": "Australian Open",
            "frenchopen": "Roland Garros",
            "wimbledon": "Wimbledon",
            "usopen": "US Open",
        }
        results = {}
        for code, title in mapping.items():
            df_s = point_df.loc[point_df['tournament'] == code]
            if df_s.empty:
                print(f"\n{title}: no rows available.")
                continue
            print(f"\n=== {title} ({len(df_s):,} rows) ===")
            out = self.cfg.output_dir / f"{code}_head_tail.md"
            render_head_tail(df_s, title=title, n=n, out_path=out, tablefmt="github", decimals=2)
            results[code] = {"head": df_s.head(n), "tail": df_s.tail(n)}
        return results

    def _export_master_summary(self, point_df: pd.DataFrame, match_stats: pd.DataFrame, results: dict):
        out = self.cfg.output_dir / 'tennis_analytics_master_summary.txt'
        lines = []
        for k in sorted(results.keys()):
            res = results[k]
            lines.append(f"{k}: {'REJECT H0' if res['overall_decision'] else 'FAIL TO REJECT H0'} "
                         f"(methods {res['summary']['methods_significant']}/{res['summary']['total_methods']})")
        with open(out, 'w') as f:
            f.write("="*100 + "\n")
            f.write("TENNIS ANALYTICS: MASTER SUMMARY REPORT (RQ1–RQ10)\n")
            f.write("="*100 + "\n\n")
            f.write(f"- Total points: {len(point_df):,}\n")
            f.write(f"- Total matches: {len(match_stats):,}\n")
            f.write(f"- Significance level: {self.cfg.alpha}\n\n")
            for ln in lines:
                f.write(ln + "\n")
        print(f"\nMASTER SUMMARY EXPORTED: {out}")
