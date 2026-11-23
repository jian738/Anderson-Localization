"""Generic job runner shared by every stage: cache check, projection, process pool.

A Job is one independent computation (one (W, E, ...) point, one replica). Its
result is a dict of arrays saved to one .npz file. Jobs already in the cache with
matching parameters are skipped, so any stage can be killed and rerun.
"""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import cache
from .config import results_dir
from .seeds import job_key, job_seed

# Ask for this many times the projected wall time before warning: projections come
# from single-process profiling, so some slack is expected, but not 2x.
SLOWDOWN_WARN = 2.0


@dataclass
class Job:
    """One cached computation.

    stage:       subdirectory, e.g. 'stage1'
    kind:        job type; also selects the random stream family
    params:      every parameter that affects the result (stored and checked)
    fn:          module-level function fn(params, seed_sequence) -> dict of arrays
    seed_params: parameters that define the disorder stream; defaults to params.
                 Narrower when two jobs must see the SAME disorder (e.g. different
                 initial vectors).
    est_seconds: single-core time estimate, for projection and scheduling
    """
    stage: str
    kind: str
    params: dict
    fn: Callable
    seed_params: dict | None = None
    est_seconds: float = 0.0

    def seed_inputs(self) -> tuple[str, dict]:
        return self.kind, (self.params if self.seed_params is None else self.seed_params)

    def filename(self) -> str:
        def fmt(v):
            return str(int(v)) if float(v).is_integer() else repr(float(v))
        return self.kind + "__" + "_".join(f"{k}{fmt(self.params[k])}" for k in sorted(self.params)) + ".npz"

    def path(self, mode: str) -> Path:
        return results_dir(mode) / self.stage / self.filename()


def _execute(job: Job, path: Path) -> float:
    """Worker: compute one job and save it atomically. Returns elapsed seconds."""
    t0 = time.perf_counter()
    kind, sp = job.seed_inputs()
    arrays = job.fn(job.params, job_seed(kind, sp))
    elapsed = time.perf_counter() - t0
    cache.save_result(path, arrays, job.params, seed_key=job_key(kind, sp),
                      extra_meta={"kind": job.kind, "seed_kind": kind, "seed_params": sp,
                                  "elapsed_s": elapsed})
    return elapsed


def pending_jobs(jobs: list[Job], mode: str, force: bool = False) -> list[Job]:
    """Jobs whose result is not cached yet (deduplicated by file path)."""
    unique = {}
    for j in jobs:
        unique.setdefault(j.path(mode), j)
    if force:
        return list(unique.values())
    return [j for p, j in unique.items() if cache.load_matching(p, j.params) is None]


def run_jobs(jobs: list[Job], mode: str, workers: int, force: bool = False,
             log=print) -> dict:
    """Run every uncached job, largest first, and report projected vs actual time.

    Out: dict(n_total, n_run, projected_wall_s, actual_wall_s, core_s, slow).
         slow = True when actual wall time exceeded SLOWDOWN_WARN x projection;
         the caller must stop and report rather than reduce statistics.
    """
    todo = sorted(pending_jobs(jobs, mode, force), key=lambda j: -j.est_seconds)
    n_total = len({j.path(mode) for j in jobs})
    est = sum(j.est_seconds for j in todo)
    longest = max((j.est_seconds for j in todo), default=0.0)
    projected = max(est / max(workers, 1), longest)
    log(f"[{mode}] {len(todo)}/{n_total} jobs to run; projected {projected:.0f} s wall "
        f"({est:.0f} core-s on {workers} workers)")
    t0 = time.perf_counter()
    core = 0.0
    if workers <= 1 or len(todo) <= 1:
        for i, j in enumerate(todo, 1):
            core += _execute(j, j.path(mode))
            log(f"  {i}/{len(todo)} {j.filename()}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_execute, j, j.path(mode)): j for j in todo}
            for i, f in enumerate(as_completed(futs), 1):
                core += f.result()
                if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                    log(f"  {i}/{len(todo)} done ({time.perf_counter() - t0:.0f} s)")
    actual = time.perf_counter() - t0
    slow = bool(todo) and projected > 5 and actual > SLOWDOWN_WARN * projected
    log(f"[{mode}] actual {actual:.0f} s wall, {core:.0f} core-s"
        + ("  ** SLOWER THAN 2x PROJECTION: stop and report **" if slow else ""))
    return dict(n_total=n_total, n_run=len(todo), projected_wall_s=projected,
                actual_wall_s=actual, core_s=core, slow=slow)


def load(job: Job, mode: str) -> dict:
    """Arrays of a finished job (raises if it has not been run)."""
    loaded = cache.load_matching(job.path(mode), job.params)
    if loaded is None:
        raise FileNotFoundError(f"{job.path(mode)} missing: run the stage first")
    return loaded[0]

