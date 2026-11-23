"""Project-wide constants and paths.

Stage-specific parameter grids are added in the stage that first uses them,
so nothing here is untested.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
DOCS_RESULTS_DIR = REPO_ROOT / "docs" / "results"

# Generated once on 2026-11-23 with np.random.SeedSequence().entropy.
# Never change it: every job's seed is derived from it (anderson/seeds.py), and the
# cache refuses files written under a different master seed.
MASTER_SEED = 167665345126119009673168625509324319668

# M2 Max: 8 performance + 4 efficiency cores. Efficiency cores would straggle on
# equal-sized jobs, so the default uses only the performance cores.
DEFAULT_WORKERS = 8

MODES = ("quick", "full")


def results_dir(mode: str) -> Path:
    """Cache directory for a run mode ('quick' or 'full'); the two never mix."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return RESULTS_DIR / mode
