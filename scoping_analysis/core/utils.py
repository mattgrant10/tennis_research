"""
Utilities: logging, timers, tabulate rendering with 2 significant figures, and DF helpers.
"""

from __future__ import annotations
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tabulate import tabulate

# -------- Logging ----------
def setup_logging(log_file: str, level=logging.INFO):
    logger = logging.getLogger()
    logger.setLevel(level)
    # avoid duplicate handlers
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(ch)
        logger.addHandler(fh)

def log_message(msg: str, level: str = "info"):
    logger = logging.getLogger()
    getattr(logger, level.lower(), logger.info)(msg)

# -------- Timers ----------
def _now():
    return datetime.now().strftime("%H:%M:%S")

try:
    import psutil
    _PSUTIL=True
except Exception:
    _PSUTIL=False

def _mem():
    if _PSUTIL:
        p = psutil.Process()
        rss = p.memory_info().rss / (1024**3)
        return f"{rss:,.2f} GB"
    return "n/a"

class Timer:
    def __init__(self, label: str): self.label, self.t0 = label, None
    def __enter__(self):
        self.t0 = time.perf_counter()
        print(f"[{_now()}] ▶️  {self.label}... (mem: {_mem()})")
        return self
    def __exit__(self, exc_type, exc, tb):
        dt = time.perf_counter() - self.t0
        print(f"[{_now()}] ✅  {self.label} done in {dt:,.2f}s (mem: {_mem()})")

# -------- Two significant-figures display helpers ----------
def _format_sigfig(x, sig: int = 2) -> str:
    if pd.isna(x):
        return ""
    try:
        # Use general format (.g) for significant figures
        return f"{float(x):.{sig}g}"
    except Exception:
        return str(x)

def df_to_sigfig_str(df: pd.DataFrame, sig: int = 2) -> pd.DataFrame:
    """Return a copy where numeric columns are formatted as strings with sig figures."""
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        out[c] = out[c].map(lambda v: _format_sigfig(v, sig))
    return out

def render_tabulate(df: pd.DataFrame,
                    title: Optional[str] = None,
                    tablefmt: str = "github",
                    max_rows: int = 60,
                    sig: int = 2,
                    save_path: Optional[Path] = None) -> str:
    """
    Format a DataFrame with two significant figures and render as tabulate.
    """
    dfx = df_to_sigfig_str(df.head(max_rows), sig=sig)
    s = tabulate(dfx, headers="keys", tablefmt=tablefmt, showindex=False, numalign="right")
    if title:
        print(f"\n{title}\n{s}")
    else:
        print("\n" + s)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(s + "\n")
    return s

def render_head_tail(df: pd.DataFrame,
                     title: str,
                     n: int,
                     out_path: Optional[Path] = None,
                     tablefmt: str = "github",
                     sig: int = 2):
    """
    Render head and tail of df with tabulate (2 sig figs), optionally save to Markdown.
    """
    head_tbl = render_tabulate(df.head(n), f"{title} — head({n})", tablefmt=tablefmt, sig=sig)
    tail_tbl = render_tabulate(df.tail(n), f"{title} — tail({n})", tablefmt=tablefmt, sig=sig)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(f"# {title}\n\n## Head({n})\n\n{head_tbl}\n\n## Tail({n})\n\n{tail_tbl}\n")
