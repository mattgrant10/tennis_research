"""
CLI entrypoint. Examples:
  python -m scoping_analysis.run_analysis --base-dir "/path/to/Point by Point"
  python -m scoping_analysis.run_analysis --base-dir "/..." --rq-blocks rq1_3 rq4_6
"""

from __future__ import annotations
import argparse
from pathlib import Path
from .config import Settings
from .core.framework import TennisAnalyticsFramework

def parse_args():
    p = argparse.ArgumentParser(description="Run Tennis Analytics RQ1–RQ10 analysis.")
    p.add_argument("--base-dir", type=str, required=True,
                   help="Top folder containing year/tournament *-points.csv files.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Output directory (defaults to scoping_analysis/output)")
    p.add_argument("--alpha", type=float, default=0.01, help="Significance level")
    p.add_argument("--bootstrap", type=int, default=200, help="Bootstrap iterations")
    p.add_argument("--max-rq1-points", type=int, default=100000, help="Cap on point sample for RQ1")
    p.add_argument("--rq-blocks", nargs="+", default=["rq1_3","rq4_6","rq7_10"],
                   choices=["rq1_3","rq4_6","rq7_10"],
                   help="Which blocks of RQs to run")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = Settings(
        alpha=args.alpha,
        n_bootstrap=args.bootstrap,
        base_dir=Path(args.base_dir),
        output_dir=Path(args.output_dir) if args.output_dir else Settings().output_dir,
        max_points_rq1_sample=args.max_rq1_points
    ).finalize()

    fw = TennisAnalyticsFramework(cfg=cfg)
    fw.run(rq_blocks=tuple(args.rq_blocks))

if __name__ == "__main__":
    main()
