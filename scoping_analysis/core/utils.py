"""
Utilities: logging, timers, tabulate rendering with 2 decimal places, and DF helpers.
"""

from __future__ import annotations
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas as pd
try:
    from tabulate import tabulate
except Exception:  # pragma: no cover - fallback if tabulate isn't installed
    def tabulate(data, headers="keys", tablefmt="github", showindex=False, numalign="right"):
        if hasattr(data, "to_string"):
            return data.to_string(index=showindex)
        return str(data)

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

# -------- Two-decimal-place display helpers ----------
def _format_decimal(x, decimals: int = 2) -> str:
    if pd.isna(x):
        return "NaN"
    try:
        return f"{float(x):.{decimals}f}"
    except Exception:
        return str(x)

def df_to_decimal_str(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Return a copy where numeric columns are formatted as strings with fixed decimals."""
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        out[c] = out[c].map(lambda v: _format_decimal(v, decimals))
    return out

def render_tabulate(df: pd.DataFrame,
                    title: Optional[str] = None,
                    tablefmt: str = "github",
                    max_rows: int = 60,
                    decimals: int = 2,
                    save_path: Optional[Path] = None) -> str:
    """
    Format a DataFrame with fixed decimal places and render via ``tabulate``.
    """
    dfx = df_to_decimal_str(df.head(max_rows), decimals=decimals)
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
                     decimals: int = 2,
                     cols_per_group: int = 5) -> list[tuple[list[str], str, str]]:
    """Render head and tail of ``df`` in column groups using :func:`render_tabulate`.

    Wide tables become difficult to read when rendered in a single block.  This helper
    splits the DataFrame into groups of at most ``cols_per_group`` columns and renders
    the head and tail for each group separately.  Optionally writes the output to a
    Markdown file.

    Returns
    -------
    list of tuple
        Each element contains ``(columns, head_table, tail_table)`` for a column group.
    """

    col_groups = [df.columns[i:i + cols_per_group]
                  for i in range(0, len(df.columns), cols_per_group)]
    rendered: list[tuple[list[str], str, str]] = []
    for idx, cols in enumerate(col_groups, start=1):
        sub = df[list(cols)]
        head_title = f"{title} — cols {idx} head({n})"
        tail_title = f"{title} — cols {idx} tail({n})"
        head_tbl = render_tabulate(sub.head(n), head_title,
                                   tablefmt=tablefmt, decimals=decimals)
        tail_tbl = render_tabulate(sub.tail(n), tail_title,
                                   tablefmt=tablefmt, decimals=decimals)
        rendered.append((list(cols), head_tbl, tail_tbl))

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(f"# {title}\n\n")
            for i, (cols, head_tbl, tail_tbl) in enumerate(rendered, start=1):
                col_str = ", ".join(cols)
                f.write(f"## Columns {i}: {col_str} — Head({n})\n\n{head_tbl}\n\n")
                f.write(f"## Columns {i}: {col_str} — Tail({n})\n\n{tail_tbl}\n\n")

    return rendered


def consolidate_outputs_to_pdf(source_dir: Path, pdf_path: Path) -> None:
    """Combine all files in ``source_dir`` into a single multi-page PDF.

    Text files are rendered on their own page using a monospaced font while
    image files are inserted as full-page figures. Existing PDFs are ignored to
    avoid recursion.
    """

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source_dir.rglob('*') if p.is_file())
    with PdfPages(pdf_path) as pdf:
        for p in files:
            suffix = p.suffix.lower()
            if suffix == '.pdf':
                continue
            if suffix in {'.png', '.jpg', '.jpeg'}:
                img = plt.imread(p)
                fig, ax = plt.subplots()
                ax.imshow(img)
                ax.axis('off')
            else:
                text = p.read_text(encoding='utf-8', errors='ignore')
                fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4 portrait
                ax.axis('off')
                ax.text(0.01, 0.99, text, ha='left', va='top', fontsize=8, family='monospace')
            pdf.savefig(fig)
            plt.close(fig)
