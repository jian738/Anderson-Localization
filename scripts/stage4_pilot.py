"""Stage 4 cost pilot. Writes JSON, runs no production jobs.

Usage: python scripts/stage4_pilot.py OUT.json
A: seconds per realisation for L = 6..16 with 8 concurrent workers (as production).
B: per-realisation sd of mean r~ (10 % window) and <r~> at W = 15, 16.5, 18 for L = 6..12,
   to estimate the slope difference between sizes and hence the realisations needed for
   a crossing error <= 0.2 in W. Seeds are fixed and separate from production streams.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from anderson import levels3d as lv

WORKERS = 8
PILOT_SEED = 20261124   # pilot only; production uses anderson.seeds


def one(args):
    L, W, seed = args
    t0 = time.perf_counter()
    r = lv.realisation_r(L, W, np.random.default_rng(seed))
    return time.perf_counter() - t0, r[0.10][0]


def main(out):
    res = dict(timing={}, stats={})
    with ProcessPoolExecutor(WORKERS) as ex:
        for L in (6, 8, 10, 12, 14, 16):
            n = 16 if L >= 14 else 32
            t = [x[0] for x in ex.map(one, [(L, 16.5, PILOT_SEED + 1000 * L + i) for i in range(n)])]
            res["timing"][L] = dict(mean_s=float(np.mean(t)), sd_s=float(np.std(t)), n=n)
            print("timing", L, res["timing"][L], flush=True)
        for L in (6, 8, 10, 12):
            n = 400 if L <= 8 else 200
            for W in (15.0, 16.5, 18.0):
                m = [x[1] for x in ex.map(one, [(L, W, PILOT_SEED + 7 + 100000 * L + 1000 * int(W * 10) + i)
                                                for i in range(n)])]
                d = dict(mean=float(np.mean(m)), sd=float(np.std(m, ddof=1)), n=n,
                         se=float(np.std(m, ddof=1) / np.sqrt(n)))
                res["stats"][f"{L}_{W}"] = d
                print("stats", L, W, d, flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
