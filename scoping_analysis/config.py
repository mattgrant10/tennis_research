"""
Global configuration for Tennis Analytics: Hypothesis-Driven Statistical Analysis
-------------------------------------------------------------------------------

Centralizes tunables, paths, seeds, and reporting options.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import os
import random
from datetime import datetime
import numpy as np

@dataclass
class Settings:
    # --- Core experiment configuration ---
    alpha: float = 0.01               # Significance level (Holm-Bonferroni downstream-ready)
    n_bootstrap: int = 200            # Bootstrap iterations for CIs
    random_seed: int = 42             # Reproducibility

    # --- Data and output locations ---
    base_dir: Path | None = None      # If None, must be provided via CLI
    output_dir: Path = Path(__file__).resolve().parent / "output"
    run_dir: Path | None = None       # Date-stamped run directory

    # --- Temporal splits ---
    test_years: tuple[int, ...] = (2023, 2024)
    # train/val years inferred as complement of test_years present in the data

    # --- Performance / sampling knobs ---
    max_points_rq1_sample: int = 100_000  # cap for RQ1 point-level fit (speed safety)

    # --- Visualization defaults ---
    dpi: int = 300

    # --- Optional accelerators ---
    use_torch_if_available: bool = True   # enable torch logistic on MPS if present

    # --- Surface mapping (kept here for transparency) ---
    surface_map: dict[str, str] = field(default_factory=lambda: {
        'ausopen': 'Hard',
        'frenchopen': 'Clay',
        'wimbledon': 'Grass',
        'usopen': 'Hard',
    })

    def finalize(self):
        """Finalize settings: seeds, output dirs, environment-based overrides."""
        # Seed everything deterministically
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)

        # Create date-time stamped run directory structure for uniqueness
        base_output = self.output_dir
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = base_output / timestamp
        self.output_dir = self.run_dir / "files"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Optional: allow environment override for BASE_DIR
        env_base = os.environ.get("TENNIS_BASE_DIR", "")
        if env_base and self.base_dir is None:
            self.base_dir = Path(env_base).expanduser()

        if self.base_dir is not None:
            self.base_dir = Path(self.base_dir).expanduser()

        return self
