"""Stage 4: level-spacing ratio <r~>(W, L) on periodic L^3 cubes (docs/analytics.tex Sec. 6).

Pre-registered criteria: docs/results/stage-4-acceptance.md. Design (option b, approved
2026-11-24): L = 6-14, per-point SE target 0.0012 in <r~> (10 % window), dense W = 13-19.
The independent unit is one realisation; each job stores the per-realisation means.
"""
import numpy as np

from . import levels3d as lv
from .jobs import Job, load

STAGE = "stage4"
KIND = "levels"
FRACS = (0.10, 0.05)          # 0.10 is the analysis window; 0.05 is the sensitivity check

# Pilot (scripts/stage4_pilot.py, 8 workers): seconds per realisation.
SEC_PER_REAL = {4: 0.0005, 6: 0.0026, 8: 0.018, 10: 0.113, 12: 0.81, 14: 4.15}

# Realisations per dense point: (pilot sd at W = 16.5 / 0.0012)^2, rounded up. L = 14 sd
# extrapolated as L^-1.39 from L = 8-12 (0.020). Batches keep a job under ~2 min so a
# killed run loses little and the pool stays balanced.
N_REAL = {6: 3500, 8: 1400, 10: 700, 12: 480, 14: 300}
BATCH = {6: 3500, 8: 1400, 10: 700, 12: 120, 14: 25}
N_COARSE = 200                # limit points only need ~0.002-0.005 (C1/C2 tolerance 0.01)

# Dense grid extended from the planned 14 down to 13 before any data: the pilot put the
# L = 8/12 crossing at or below W = 15 (deviation from criterion B, approved).
DENSE_W = tuple(float(w) for w in np.arange(13.0, 19.001, 0.25))
COARSE_W = (6.0, 7.0, 8.0, 9.0, 10.0, 22.0, 24.0, 26.0, 30.0)

GRIDS = {
    "full": dict(L=(6, 8, 10, 12, 14), dense=DENSE_W, coarse=COARSE_W,
                 n_real=N_REAL, batch=BATCH, n_coarse=N_COARSE),
    "quick": dict(L=(4, 6), dense=(15.0, 16.5, 18.0), coarse=(8.0, 26.0),
                  n_real={4: 40, 6: 40}, batch={4: 20, 6: 20}, n_coarse=20),
}


def _run_levels(p: dict, seed) -> dict:
    """Job body: n_real realisations at (L, W). Out: per-realisation means and counts."""
    rng = np.random.default_rng(seed)
    out = {f: ([], []) for f in FRACS}
    for _ in range(int(p["n_real"])):
        r = lv.realisation_r(int(p["L"]), float(p["W"]), rng, FRACS)
        for f in FRACS:
            out[f][0].append(r[f][0])
            out[f][1].append(r[f][1])
    return {"r10": np.array(out[0.10][0]), "n10": np.array(out[0.10][1]),
            "r05": np.array(out[0.05][0]), "n05": np.array(out[0.05][1])}


def level_job(L: int, W: float, batch: int, n_real: int) -> Job:
    """One batch of realisations. The seed depends on (L, W, batch) only, so changing the
    number of batches never changes an existing batch's stream."""
    return Job(stage=STAGE, kind=KIND, fn=_run_levels,
               params=dict(L=L, W=W, batch=batch, n_real=n_real),
               seed_params=dict(L=L, W=W, batch=batch),
               est_seconds=n_real * SEC_PER_REAL[L])


def stage4_jobs(mode: str) -> dict[tuple, list[Job]]:
    """{(L, W): [batch jobs]} for every grid point of the mode."""
    g = GRIDS[mode]
    out = {}
    for L in g["L"]:
        for W in g["dense"]:
            n, b = g["n_real"][L], g["batch"][L]
            out[(L, W)] = [level_job(L, W, i, min(b, n - i * b)) for i in range(-(-n // b))]
        for W in g["coarse"]:
            n, b = g["n_coarse"], min(g["batch"][L], g["n_coarse"])
            out[(L, W)] = [level_job(L, W, i, min(b, n - i * b)) for i in range(-(-n // b))]
    return out


def point_samples(mode: str, key: str = "r10") -> dict[tuple, np.ndarray]:
    """{(L, W): per-realisation mean r~ pooled over batches} from the cache."""
    return {k: np.concatenate([np.asarray(load(j, mode)[key]) for j in js])
            for k, js in stage4_jobs(mode).items()}
