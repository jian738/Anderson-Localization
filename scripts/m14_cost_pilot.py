"""Measured cost pilot for M = 14 bars (Stage 3 follow-up). Writes JSON, runs no production jobs.

Usage: python scripts/m14_cost_pilot.py OUT.json
Everything uses 8 concurrent workers (as production does) and n_qr = stage2.N_QR.
Phases: A time per step (M = 12 calibration vs the Stage 2 value, 14, 16);
B the pre-registered QR-interval rule at M = 14; C variance factor c and Lambda_14(W).
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from anderson import bar3d as b3, stage2

WORKERS = 8


def timing(args):
    M, seed = args
    s = b3.init_bar(M, 16.5, 0.0, seed, n_qr=stage2.N_QR, block_steps=stage2.BLOCK_STEPS, burn_blocks=2)
    t = time.perf_counter()
    b3.advance(s, 15)
    return (time.perf_counter() - t) / (15 * stage2.BLOCK_STEPS) * 1e6   # us per step


def gamma_at(args):
    M, W, n_qr = args
    s = b3.init_bar(M, W, 0.0, 1234, n_qr=n_qr, block_steps=600, burn_blocks=4)
    b3.advance(s, 10)
    return float(b3.exponents(s)[-1])


def variance(args):
    M, W, seed, target = args
    s = b3.init_bar(M, W, 0.0, seed, n_qr=stage2.N_QR, block_steps=stage2.BLOCK_STEPS,
                    burn_blocks=stage2.BURN_BLOCKS)
    t = time.perf_counter()
    ok = b3.run_to_precision(s, target, 100, 600)
    el = time.perf_counter() - t
    g, se = b3.gamma_min(s)
    lam = 1 / (M * g)
    steps = s.recorded_steps
    return dict(M=M, W=W, Lambda=lam, rel_se=se / g, steps=int(steps), ok=bool(ok),
                c=(se / g) ** 2 * steps / (lam * M), us_per_step=el / steps * 1e6)


def main(out):
    res = {"load_avg_start": os.getloadavg()}
    with ProcessPoolExecutor(WORKERS) as ex:
        res["A_us_per_step"] = {}
        for M in (12, 14, 16):
            v = list(ex.map(timing, [(M, 100 + i) for i in range(WORKERS)]))
            res["A_us_per_step"][M] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), all=v)
            print("A", M, np.mean(v), flush=True)
        jobs = [(14, W, n) for W in (8.0, 16.5, 24.0) for n in (2, 5, 10, 15)]
        g = list(ex.map(gamma_at, jobs))
        res["B_gamma"] = {f"{W}|{n}": v for (M, W, n), v in zip(jobs, g)}
        print("B done", flush=True)
        Ws = (14.0, 15.0, 16.0, 16.5, 17.0, 17.5, 18.0, 19.0)
        res["C"] = list(ex.map(variance, [(14, W, 700 + i, 0.012) for i, W in enumerate(Ws)]))
        print("C done", flush=True)
    res["load_avg_end"] = os.getloadavg()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
