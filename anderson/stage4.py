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


# ---------------------------------------------------------------- fitter validation (pre-data)

# Truth for synthetic r~ data, built BEFORE production from the pilot only (a test fixture,
# not a result): r_c ~ 0.515; a_01 from the L = 12 slope -0.0069/W at nu = 1.57;
# a_11 = 0.5 makes the L = 6 slope ~ -0.0018 (pilot) via the irrelevant term; a_10 = -0.3
# with y = -2 gives a crossing drift of the size the pilot hints at. Same _basis as Stage 3,
# a_ij order i outer, j inner (n_R = 2, n_I = 1).
R_SYNTH_TRUTH = dict(wc=16.5, nu=1.57, y=-2.0, b=0.0,
                     a=[0.515, -0.0236, 0.0, -0.3, 0.50, 0.0])
SE_TARGET = 0.0012


def dense_layout(Ls=(6, 8, 10, 12, 14), Ws=DENSE_W, se=SE_TARGET):
    """(L, W, se) arrays for the dense production grid at the design SE."""
    L, W = (a.ravel().astype(float) for a in np.meshgrid(Ls, Ws, indexing="ij"))
    return L, W, np.full(L.size, se)


def validate_r_fitter(n_sets: int = 200, **model) -> dict:
    """Stage 3 validate_fitter on the r~ fixture at the production layout and design SE.
    Answers before data: can this design recover W_c, nu, y at all?"""
    from .config import MASTER_SEED
    from .stage3 import validate_fitter
    L, W, se = dense_layout()
    return validate_fitter(L, W, se, n_sets=n_sets, seed=(MASTER_SEED, 4, 1),
                           truth=R_SYNTH_TRUTH, truth_model=dict(n_R=2, n_I=1), **model)


def point_samples(mode: str, key: str = "r10") -> dict[tuple, np.ndarray]:
    """{(L, W): per-realisation mean r~ pooled over batches} from the cache."""
    return {k: np.concatenate([np.asarray(load(j, mode)[key]) for j in js])
            for k, js in stage4_jobs(mode).items()}
