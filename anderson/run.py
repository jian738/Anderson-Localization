"""Command-line entry point: python -m anderson.run <stage> [--quick] [--workers N] [--force]."""
import os

# One BLAS thread per process. Must happen before numpy is imported anywhere, so it
# sits above every other import; worker processes inherit os.environ at spawn.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402

from . import jobs, stage1  # noqa: E402
from .config import DEFAULT_WORKERS  # noqa: E402


def run_stage1(mode: str, workers: int, force: bool) -> int:
    """Compute (or reuse) all Stage 1 jobs, analyse, print acceptance. Exit code."""
    all_jobs = [j for g in stage1.stage1_jobs(mode).values() for j in g]
    timing = jobs.run_jobs(all_jobs, mode, workers, force)
    res = stage1.analyze(mode)
    print("\nAcceptance (pre-registered criteria):")
    for name, a in res["accept"].items():
        detail = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in a.items() if k != "verdict"}
        print(f"  {a['verdict']:8s} {name}: {detail}")
    if mode == "full":
        from . import plots
        plots.stage1_figures(res, mode)
    return 2 if timing["slow"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anderson.run")
    ap.add_argument("stage", choices=["stage1", "figures"])
    ap.add_argument("--quick", action="store_true", help="small sizes, smoke test (< 2 min)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    a = ap.parse_args(argv)
    mode = "quick" if a.quick else "full"
    if a.stage == "stage1":
        return run_stage1(mode, a.workers, a.force)
    if a.stage == "figures":
        from . import plots
        plots.stage1_figures(stage1.analyze(mode), mode)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
