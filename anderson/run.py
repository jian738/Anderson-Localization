"""Command-line entry point: python -m anderson.run <stage> [--quick] [--workers N] [--force]."""
import os

# One BLAS thread per process. Must happen before numpy is imported anywhere, so it
# sits above every other import; worker processes inherit os.environ at spawn.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402

from . import jobs, stage1, stage2, stage3, stage4  # noqa: E402
from .config import DEFAULT_WORKERS  # noqa: E402


def _print_accept(res: dict) -> None:
    print("\nAcceptance (pre-registered criteria):")
    for name, a in res["accept"].items():
        detail = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in a.items() if k != "verdict"}
        print(f"  {a['verdict']:8s} {name}: {detail}")


def run_stage(module, all_jobs, mode: str, workers: int, force: bool, figures) -> int:
    """Compute (or reuse) a stage's jobs, analyse, print acceptance, draw figures.

    Exit code 2 when the run took > 2x its projection (stop and report, never cut
    statistics), 0 otherwise.
    """
    timing = jobs.run_jobs(all_jobs, mode, workers, force)
    res = module.analyze(mode)
    _print_accept(res)
    if mode == "full":
        figures(res, mode)
    return 2 if timing["slow"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anderson.run")
    ap.add_argument("stage", choices=["stage1", "stage2", "stage3", "stage4", "figures"])
    ap.add_argument("--quick", action="store_true", help="small sizes, smoke test (< 2 min)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    a = ap.parse_args(argv)
    mode = "quick" if a.quick else "full"
    from . import plots
    if a.stage == "stage1":
        all_jobs = [j for g in stage1.stage1_jobs(mode).values() for j in g]
        return run_stage(stage1, all_jobs, mode, a.workers, a.force, plots.stage1_figures)
    if a.stage == "stage2":
        all_jobs = [j for g in stage2.stage2_jobs(mode).values() for j in g]
        return run_stage(stage2, all_jobs, mode, a.workers, a.force, plots.stage2_figures)
    if a.stage == "stage3":
        # No new simulation: analyses the cached Stage 2 jobs (full mode only).
        if mode != "full":
            ap.error("stage3 analyses the full Stage 2 grid; --quick is not supported")
        plots.stage3_figures(stage3.analyze(mode), mode)
        return 0
    if a.stage == "stage4":
        all_jobs = [j for g in stage4.stage4_jobs(mode).values() for j in g]
        return run_stage(stage4, all_jobs, mode, a.workers, a.force, plots.stage4_figures)
    if a.stage == "figures":
        # From cache only: analyze() raises if a stage's jobs have not been run.
        plots.stage1_figures(stage1.analyze(mode), mode)
        plots.stage2_figures(stage2.analyze(mode), mode)
        if mode == "full":
            plots.stage3_figures(stage3.load_analysis(mode), mode)
            plots.stage4_figures(stage4.load_analysis(mode), mode)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
