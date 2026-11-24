"""Stage 2: Lambda_M(W) for 3D bars, error-model checks, and the Stage-2 predictions.

Tests the first two bullets of the Sec. 3 prediction box in docs/analytics.tex:
Lambda_M(W) curves cross inside W = 14-19, and Lambda_M grows with M below the
crossing and falls above it. Crossing positions, slopes and the collapse are
Stage 3. Every number here is computed from cached job files.
"""
import json
import math

import numpy as np

from . import bar3d as b3
from .config import results_dir
from .jobs import Job, load
from .stats import block_mean_se, chi2_q, weighted_mean

STAGE = "stage2"

# ---------------------------------------------------------------- numerical choices
# n_qr = 5: chosen by the rule fixed in the plan (largest n_qr <= 15 whose gamma_1
# agrees with n_qr = 5 to 1e-8 on identical disorder, M = 8 and 12, W = 8/16.5/24).
# n_qr = 10 failed at M = 12, W = 16.5 (1.1e-7); n_qr = 5 agrees with n_qr = 2 to
# <= 8e-11. tests/test_bar3d_slow.py keeps that check.
N_QR = 5
BLOCK_STEPS = 600       # multiple of 2, 3, 5, 10, 15, 20; >> correlation time (checked: blocking)
BURN_BLOCKS = 4         # 2400 discarded steps; frame converges in ~1/(gap) ~ 10-100 steps
MIN_BLOCKS = 100        # SE of the SE ~ 7 % at 100 blocks
MAX_FACTOR = 3          # a job needing > 3x its predicted steps stops as not converged
N_KEEP = 4

# Sizing only (projection, scheduling, max_blocks); never used in the analysis.
# Measured with 8 concurrent workers, n_qr = 5 (pilot, Nov 23).
US_PER_STEP = {4: 23.3, 5: 27.2, 6: 34.8, 7: 48.4, 8: 72.0, 9: 114.2, 10: 174.1,
               11: 250.8, 12: 310.5}
C_EST = 1.0             # rel_se^2 = c xi / N; pilot c = 0.54-1.28, mean 0.89

# ---------------------------------------------------------------- grids

GRIDS = {
    "quick": dict(M=(4, 5, 6), W=(15.0, 16.5, 18.0), reps=2, target=0.03, min_blocks=20),
    # 4 reps at 0.6 % each -> 0.3 % per (M, W) point (the plan's target).
    "full": dict(M=tuple(range(4, 13)), W=tuple(np.round(np.arange(14.0, 19.001, 0.25), 3)),
                 reps=4, target=0.006, min_blocks=MIN_BLOCKS),
}
E_BAND_CENTRE = 0.0


def lambda_guess(M: int, W: float) -> float:
    """Rough Lambda for sizing runs only: linear fit to the pilot (0.98 at 14, 0.58 at
    16.5), floored at 0.35 because Lambda falls slowly on the insulating side."""
    return max(0.58 + 0.16 * (16.5 - W), 0.35)


def _run_bar(p: dict, seed) -> dict:
    s = b3.init_bar(int(p["M"]), p["W"], p["E"], seed, n_qr=int(p["n_qr"]),
                    block_steps=int(p["block_steps"]), burn_blocks=int(p["burn_blocks"]),
                    n_keep=N_KEEP)
    converged = b3.run_to_precision(s, p["target"], int(p["min_blocks"]), int(p["max_blocks"]))
    return {**b3.state_to_arrays(s), "gammas": b3.exponents(s),
            "converged": np.array(converged)}


def bar_job(M: int, W: float, rep: int, target: float, min_blocks: int,
            E: float = E_BAND_CENTRE) -> Job:
    """One replica at (M, W, E). Its disorder depends only on (M, W, E, rep), so a
    later run to a tighter target can resume from this one's saved state."""
    xi = lambda_guess(M, W) * M
    pred_blocks = max(min_blocks, math.ceil(C_EST * xi / target**2 / BLOCK_STEPS))
    params = dict(M=M, W=float(W), E=float(E), rep=rep, n_qr=N_QR, block_steps=BLOCK_STEPS,
                  burn_blocks=BURN_BLOCKS, target=target, min_blocks=min_blocks,
                  max_blocks=MAX_FACTOR * pred_blocks)
    est = (pred_blocks + BURN_BLOCKS) * BLOCK_STEPS * US_PER_STEP[M] * 1e-6
    return Job(STAGE, "bar", params, _run_bar,
               seed_params=dict(M=M, W=float(W), E=float(E), rep=rep), est_seconds=est)


def stage2_jobs(mode: str) -> dict[tuple, list[Job]]:
    """{(M, W): [replica jobs]} for a run mode."""
    g = GRIDS[mode]
    return {(M, float(W)): [bar_job(M, float(W), r, g["target"], g["min_blocks"])
                            for r in range(g["reps"])]
            for M in g["M"] for W in g["W"]}

# ---------------------------------------------------------------- per-point analysis

# Pre-registered (fixed before the production run):
Q_MIN = 0.01            # error model rejected if the replica chi2 has Q < this
BLOCK_RATIO_MAX = 1.10  # blocks too short if merging 4 raises the SE by > 10 % on average
MERGE = (1, 2, 4, 8)


def _merged_se(blocks: np.ndarray, m: int) -> float:
    """SE of the rate after merging m consecutive blocks (per replica, then pooled)."""
    n = (blocks.shape[0] // m) * m
    merged = blocks[:n].reshape(-1, m).sum(1)
    return float(block_mean_se(merged, m * BLOCK_STEPS)[1])


def point_summary(M: int, reps: list[dict]) -> dict:
    """Combine the replicas of one (M, W) point.

    In:  M; reps, list of job arrays (block_low, gammas, converged, ...).
    Out: dict with pooled gamma_1 and Lambda (blocks of all replicas treated as one
         run: they are equal-length and independent), the replica chi2, the
         leave-one-out pulls, and SE ratios after merging blocks.
    """
    low = [np.asarray(r["block_low"])[:, -1] for r in reps]
    g_r, se_r = zip(*(block_mean_se(b, BLOCK_STEPS) for b in low))
    g_r, se_r = np.array(g_r, float), np.array(se_r, float)
    pooled = np.concatenate(low)
    g, se = (float(x) for x in block_mean_se(pooled, BLOCK_STEPS))
    lam, lam_se = b3.lambda_from_gamma(g, se, M)
    _, _, chi2, dof = weighted_mean(g_r, se_r)
    pulls = []
    for i in range(len(reps)):
        others = np.concatenate([b for j, b in enumerate(low) if j != i])
        go, so = block_mean_se(others, BLOCK_STEPS)
        pulls.append(float((g_r[i] - go) / math.hypot(se_r[i], so)))
    se1 = [_merged_se(b, 1) for b in low]
    ratios = {m: float(np.mean([_merged_se(b, m) / s1 for b, s1 in zip(low, se1)])) for m in MERGE}
    sorted_ok = all(bool(np.all(np.diff(r["gammas"]) < 0)) and r["gammas"][-1] > 0 for r in reps)
    return dict(M=M, gamma=g, gamma_se=se, Lambda=lam, Lambda_se=lam_se,
                rel_err=se / g, n_blocks=int(pooled.size), steps=int(pooled.size * BLOCK_STEPS),
                rep_gamma=g_r.tolist(), rep_se=se_r.tolist(), chi2=chi2, dof=dof,
                pulls=pulls, se_ratio=ratios, sorted_positive=sorted_ok,
                converged=all(bool(r["converged"]) for r in reps),
                gamma_max=float(np.mean([r["gammas"][0] for r in reps])))


def table(mode: str) -> list[dict]:
    """One row per (M, W), from cache."""
    rows = []
    for (M, W), js in stage2_jobs(mode).items():
        rows.append({"W": W, **point_summary(M, [load(j, mode) for j in js])})
    return rows

# ---------------------------------------------------------------- predictions

def _verdict_sign(z_values, want_positive: bool) -> str:
    """pass: every difference has the predicted sign; marginal: a wrong sign within
    2 sigma; FAIL: a wrong sign beyond 2 sigma."""
    z = np.asarray(z_values) * (1 if want_positive else -1)
    if np.all(z > 0):
        return "pass"
    return "FAIL" if np.any(z < -2) else "marginal"


def _lookup(rows):
    return {(r["M"], r["W"]): r for r in rows}


def monotonic_at_edges(rows, Ms, Ws) -> dict:
    """P1: Lambda_{M'} - Lambda_M (consecutive sizes) at the lowest and highest W."""
    t = _lookup(rows)
    out = {}
    for W, want in ((Ws[0], True), (Ws[-1], False)):
        z = []
        for a, b in zip(Ms[:-1], Ms[1:]):
            ra, rb = t[(a, W)], t[(b, W)]
            z.append((rb["Lambda"] - ra["Lambda"]) / math.hypot(ra["Lambda_se"], rb["Lambda_se"]))
        out[f"W={W}"] = dict(verdict=_verdict_sign(z, want), z=[round(v, 2) for v in z],
                             predicted="increasing" if want else "decreasing")
    return out


def rough_crossings(rows, Ms, Ws) -> list[dict]:
    """P2 (descriptive): where Lambda_{M'} - Lambda_M changes sign, by linear
    interpolation between the bracketing grid points. No error bars: Stage 3 does it
    properly. A pair 'crosses in the window' if the difference is > +2 sigma at the
    low edge and < -2 sigma at the high edge."""
    t = _lookup(rows)
    out = []
    for i, a in enumerate(Ms):
        for b in Ms[i + 1:]:
            d = np.array([t[(b, W)]["Lambda"] - t[(a, W)]["Lambda"] for W in Ws])
            s = np.array([math.hypot(t[(a, W)]["Lambda_se"], t[(b, W)]["Lambda_se"]) for W in Ws])
            sign_changes = np.where(np.diff(np.sign(d)) != 0)[0]
            row = dict(M=a, M2=b, crosses=bool(d[0] > 2 * s[0] and d[-1] < -2 * s[-1]),
                       n_sign_changes=int(sign_changes.size), W_x=None, Lambda_x=None)
            if sign_changes.size:
                j = int(sign_changes[0])
                f = d[j] / (d[j] - d[j + 1])
                row["W_x"] = float(Ws[j] + f * (Ws[j + 1] - Ws[j]))
                la = [t[(a, W)]["Lambda"] for W in (Ws[j], Ws[j + 1])]
                row["Lambda_x"] = float(la[0] + f * (la[1] - la[0]))
            out.append(row)
    return out


def odd_even(rows, Ms, Ws) -> dict:
    """Zig-zag in M at fixed W: D2(M) = Lambda_M - (Lambda_{M-1} + Lambda_{M+1}) / 2.
    Smooth curvature in M enters odd and even M alike, so mean D2(odd) - mean D2(even)
    isolates an odd/even effect (periodic odd M lack the q = (pi, pi) mode)."""
    t = _lookup(rows)
    d2 = {"odd": [], "even": []}
    for M in Ms[1:-1]:
        for W in Ws:
            r, lo, hi = t[(M, W)], t[(M - 1, W)], t[(M + 1, W)]
            v = r["Lambda"] - (lo["Lambda"] + hi["Lambda"]) / 2
            s = math.sqrt(r["Lambda_se"]**2 + (lo["Lambda_se"]**2 + hi["Lambda_se"]**2) / 4)
            d2["odd" if M % 2 else "even"].append((v, s))
    out = {}
    for k, vs in d2.items():
        v, s = np.array(vs).T
        out[k] = dict(mean=float(v.mean()), se=float(np.sqrt(np.sum(s**2)) / len(v)), n=len(v))
    # Neighbouring D2 values share points, so this z is approximate (errors are
    # somewhat anti-correlated between odd and even, which makes it conservative).
    out["z_odd_minus_even"] = float((out["odd"]["mean"] - out["even"]["mean"])
                                    / math.hypot(out["odd"]["se"], out["even"]["se"]))
    return out


def error_model(rows) -> dict:
    """Replica chi2 summed over all points, pulls, and blocking ratios."""
    chi2 = sum(r["chi2"] for r in rows)
    dof = sum(r["dof"] for r in rows)
    pulls = np.concatenate([r["pulls"] for r in rows])
    ratios = {m: float(np.mean([r["se_ratio"][m] for r in rows])) for m in MERGE}
    ratio_se = {m: float(np.std([r["se_ratio"][m] for r in rows], ddof=1) / math.sqrt(len(rows)))
                for m in MERGE}
    Q = chi2_q(chi2, dof)
    return dict(chi2=chi2, dof=dof, Q=Q, pull_sd=float(pulls.std(ddof=1)),
                pull_mean=float(pulls.mean()), n_pulls=int(pulls.size),
                se_ratio=ratios, se_ratio_se=ratio_se,
                verdict_chi2="pass" if Q >= Q_MIN else "FAIL",
                verdict_blocking="pass" if ratios[4] <= BLOCK_RATIO_MAX else "FAIL")


def analyze(mode: str) -> dict:
    """All Stage 2 analyses from cache; writes results/{mode}/stage2/analysis.json."""
    g = GRIDS[mode]
    Ms, Ws = list(g["M"]), [float(w) for w in g["W"]]
    rows = table(mode)
    err = error_model(rows)
    mono = monotonic_at_edges(rows, Ms, Ws)
    cross = rough_crossings(rows, Ms, Ws)
    n_cross = sum(c["crosses"] for c in cross)
    accept = {
        "A1 all jobs converged": dict(verdict="pass" if all(r["converged"] for r in rows) else "FAIL",
                                      n_points=len(rows)),
        "A2 replica chi2 (error model)": dict(verdict=err["verdict_chi2"], chi2=err["chi2"],
                                              dof=err["dof"], Q=err["Q"]),
        "A3 blocking plateau": dict(verdict=err["verdict_blocking"], ratio_merge4=err["se_ratio"][4]),
        "A4 exponents sorted and positive": dict(
            verdict="pass" if all(r["sorted_positive"] for r in rows) else "FAIL"),
        **{f"P1 monotonic in M at {k}": v for k, v in mono.items()},
        "P2 every pair crosses in window": dict(
            verdict="pass" if n_cross == len(cross) else "FAIL", n_cross=n_cross, n_pairs=len(cross)),
    }
    res = dict(mode=mode, grid=dict(M=Ms, W=Ws, reps=g["reps"], target=g["target"]),
               n_qr=N_QR, block_steps=BLOCK_STEPS, burn_steps=BURN_BLOCKS * BLOCK_STEPS,
               rows=rows, error_model=err, monotonic=mono, crossings=cross,
               odd_even=odd_even(rows, Ms, Ws) if len(Ms) >= 4 else None, accept=accept)
    path = results_dir(mode) / STAGE / "analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))
    return res
