"""Diagnostic for Stage 4 criterion C2 (localized limit). Writes JSON; not production data.

Usage: python scripts/stage4_c2_diagnostic.py OUT.json
Question: production gave <r~> = 0.410 at W = 30, L = 14 (Poisson 0.386), falling with L.
Is that slow convergence (r~ -> 0.386 at larger W or L) or a systematic offset (a bug or a
window effect)? Runs L = 6-12 at W = 40, 60, 100 with 200 realisations each (fixed seeds,
separate from production streams). Criterion C2 itself is not changed by this.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from anderson import levels3d as lv

SEED = 20261125


def point(args):
    L, W = args
    rng = np.random.default_rng([SEED, L, W])
    m = [lv.realisation_r(L, float(W), rng, (0.10,))[0.10][0] for _ in range(200)]
    return L, W, float(np.mean(m)), float(np.std(m, ddof=1) / np.sqrt(len(m)))


def main(out):
    grid = [(L, W) for L in (6, 8, 10, 12) for W in (40, 60, 100)]
    with ProcessPoolExecutor(4) as ex:
        res = [dict(L=L, W=W, r=r, se=se) for L, W, r, se in ex.map(point, grid)]
    for d in res:
        print(d, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
