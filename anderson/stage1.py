"""Stage 1: job grids, analysis and acceptance checks for the 1D chain.

Tests the boxed prediction of docs/analytics.tex Sec. 2 (Eqs. thouless, KW, and
the ln T statistics of Sec. 2.7). Every number in the analysis comes from cached
job files, so figures and reports can be regenerated without recomputing.
"""
import json
import math

import numpy as np

from . import transfer1d as t1
from .config import results_dir
from .jobs import Job, load
from .stats import chi2_q, mean_se, weighted_linear_fit

STAGE = "stage1"
NS_PER_CHAIN_STEP = 12e-9     # measured 11.4 ns (profiling, Nov 23)
NS_PER_SITE_SAMPLE = 8e-9     # transfer product, 4 entries per site (estimate)

INITS = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (1.0, 1.0), 3: (0.3, -0.7)}

# Pre-registered analysis choices (fixed before looking at production data).
EXTRAP_W = (0.25, 0.5, 1.0, 2.0)   # W values used for the W -> 0 extrapolation
Q_ADD_W4 = 0.01                    # add a W^4 term only if the a + bW^2 fit has Q < this
FAIL_DEV = 0.05                    # "perturbation theory fails": |ratio - 1| > 5 %


# ---------------------------------------------------------------- job functions

def _run_lyap(p: dict, seed) -> dict:
    g = t1.lyapunov_1d_chains(p["W"], p["E"], int(p["N"]), int(p["chains"]), seed,
                              burn=int(p["burn"]), init=INITS[int(p["init"])])
    return {"gamma_chains": g}


def growth_checkpoints(xi_g: float, burn: int, steps: int) -> np.ndarray:
    """Checkpoints for the transient study: multiples of xi, fixed N, and burn + N."""
    lengths = (2_000, 5_000, 20_000, 100_000)
    cps = {0, burn, steps}
    cps |= {round(f * xi_g) for f in (0.25, 0.5, 1, 2, 3, 5, 10, 20, 50)}
    cps |= {n for n in lengths} | {burn + n for n in lengths}
    return np.array(sorted(c for c in cps if 0 <= c <= steps), dtype=np.int64)


def _run_growth(p: dict, seed) -> dict:
    cps = growth_checkpoints(xi_guess(p["W"], p["E"]), int(p["burn"]), int(p["steps"]))
    S = t1.log_growth(p["W"], p["E"], int(p["steps"]), int(p["chains"]), seed, cps)
    return {"checkpoints": cps, "S": S}


def _run_lnT(p: dict, seed) -> dict:
    return {"lnT": t1.ln_transmission_samples(p["W"], p["E"], int(p["L"]),
                                              int(p["samples"]), seed)}


# ---------------------------------------------------------------- job grids

def xi_guess(W: float, E: float) -> float:
    """Rough xi for sizing runs only (never used in the analysis). Floor 5 sites."""
    if abs(E) >= 2:
        return 5.0
    base = t1.xi_kappus_wegner(W) if E == 0 else t1.xi_thouless(W, E)
    return max(base, 5.0)


def _round_up(n: float, step: int = 100) -> int:
    return int(math.ceil(n / step) * step)


def lyap_job(W, E, rel_err, n_min, chains_min, init=0, n_xi=100, burn_xi=10) -> Job:
    """Job sized so that gamma has relative error ~rel_err.

    N >= n_xi * xi (bias from the window edges is O(xi/N)), burn = burn_xi * xi, and
    chains from rel_err^2 ~ xi / (N * chains) (1D: Var(gamma_chain) ~ gamma / N).
    """
    xg = xi_guess(W, E)
    N = _round_up(max(n_min, n_xi * xg))
    burn = _round_up(burn_xi * xg)
    chains = max(chains_min, math.ceil(xg / (rel_err**2 * N)))
    params = dict(W=W, E=E, N=N, chains=chains, burn=burn, init=init)
    return Job(STAGE, "lyap", params, _run_lyap,
               seed_params={k: v for k, v in params.items() if k != "init"},
               est_seconds=(N + burn) * chains * NS_PER_CHAIN_STEP)


def _fixed_lyap(W, E, N, chains, burn, init) -> Job:
    params = dict(W=W, E=E, N=N, chains=chains, burn=burn, init=init)
    return Job(STAGE, "lyap", params, _run_lyap,
               seed_params={k: v for k, v in params.items() if k != "init"},
               est_seconds=(N + burn) * chains * NS_PER_CHAIN_STEP)


def _growth_job(W, E, chains, tail) -> Job:
    burn = _round_up(10 * xi_guess(W, E))
    params = dict(W=W, E=E, chains=chains, burn=burn, steps=burn + tail)
    return Job(STAGE, "growth", params, _run_growth,
               est_seconds=(burn + tail) * chains * NS_PER_CHAIN_STEP)


def _lnT_job(W, E, x, samples) -> Job:
    L = max(1, round(x * t1.xi_thouless(W, E)))
    params = dict(W=W, E=E, L=L, samples=samples)
    return Job(STAGE, "lnT", params, _run_lnT, est_seconds=L * samples * NS_PER_SITE_SAMPLE)


def _escan_energies(mode: str) -> tuple[list[float], set[float]]:
    """(all energies, the subset scanned at higher precision)."""
    if mode == "quick":
        main = np.round(np.arange(-2.4, 2.4001, 0.4), 3)
        fine = {0.0, 0.01, -0.01, 0.05, -0.05}
    else:
        main = np.round(np.arange(-2.4, 2.4001, 0.05), 3)
        zoom0 = [0, .001, .002, .005, .01, .015, .02, .03, .04, .06, .08, .1, .15, .2]
        fine = {s * e for e in zoom0 for s in (1, -1)}
        fine |= {round(e, 3) for e in np.arange(0.9, 1.1001, 0.01)}   # E = 1 anomaly
    energies = sorted({float(e) + 0.0 for e in main} | {float(e) + 0.0 for e in fine})
    return energies, {float(e) + 0.0 for e in fine}


def stage1_jobs(mode: str) -> dict[str, list[Job]]:
    """All Stage 1 jobs, grouped by the test they serve."""
    q = mode == "quick"
    eps, n_min, c_min = (1e-2, 10_000, 200) if q else (1e-3, 10_000, 1_000)
    Ws = (0.5, 1.0, 2.0) if q else (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
    Es = (0.0, 0.5) if q else (0.0, 0.5, 0.7, 0.9, 1.0, 1.1)
    groups = {"extrap": [lyap_job(W, E, eps, n_min, c_min) for W in Ws for E in Es]}
    # Replicates the doc's sandbox protocol: W = 1, N = 2e4, 4000 chains, (1, 0), no burn.
    groups["sandbox"] = [_fixed_lyap(1.0, E, 20_000, 500 if q else 4_000, 0, 0)
                         for E in (0.0, 0.5, 1.0)]
    groups["growth"] = [_growth_job(W, E, 1_000 if q else 10_000, 20_000 if q else 100_000)
                        for W in ((1.0,) if q else (0.5, 1.0, 2.0))
                        for E in ((0.0, 0.5) if q else (0.0, 0.5, 1.0))]
    groups["init"] = [_fixed_lyap(1.0, 0.5, 5_000 if q else 20_000, 500 if q else 4_000, b, i)
                      for b in (0, 1_000) for i in INITS]
    energies, fine = _escan_energies(mode)
    groups["escan"] = [lyap_job(1.0, E, (5e-3 if q else 1e-3) if E in fine else (1e-2 if q else 2e-3),
                                n_min, c_min, n_xi=50) for E in energies]
    xs = (0.3, 1, 3, 10) if q else (0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10)
    groups["lnT"] = [_lnT_job(W, 0.5, x, 10_000 if q else 100_000)
                     for W in ((1.0,) if q else (0.5, 1.0, 2.0)) for x in xs]
    return groups


# ---------------------------------------------------------------- analysis helpers

def _xi(job: Job, mode: str) -> tuple[float, float]:
    """(xi, se) of a lyap job; se by error propagation from gamma's SE across chains."""
    g, se = mean_se(load(job, mode)["gamma_chains"])
    return 1.0 / g, se / g**2


def reference_xi(W: float, E: float) -> float:
    """Analytical prediction: Kappus-Wegner at E = 0, Thouless otherwise."""
    return t1.xi_kappus_wegner(W) if E == 0 else t1.xi_thouless(W, E)


def _extrapolate(Ws, r, se) -> dict:
    """Fit ratio = a + b W^2 (+ c W^4 only if Q < Q_ADD_W4). Pre-registered rule."""
    W2 = np.asarray(Ws) ** 2
    fits = {"W2": weighted_linear_fit(np.c_[np.ones_like(W2), W2], r, se)}
    if fits["W2"]["Q"] < Q_ADD_W4:
        fits["W4"] = weighted_linear_fit(np.c_[np.ones_like(W2), W2, W2**2], r, se)
    out = {}
    for name, f in fits.items():
        a, a_se = f["coef"][0], math.sqrt(f["cov"][0, 0])
        out[name] = dict(coef=[float(c) for c in f["coef"]],   # in powers of W^2
                         a=a, a_se=a_se, b=f["coef"][1], b_se=math.sqrt(f["cov"][1, 1]),
                         chi2=f["chi2"], dof=f["dof"], Q=f["Q"], z=(a - 1) / a_se)
    out["used"] = "W4" if "W4" in fits else "W2"
    return out


def _verdict(z: float) -> str:
    return "pass" if abs(z) <= 2 else ("marginal" if abs(z) <= 3 else "FAIL")


# ---------------------------------------------------------------- analyses

def analyze_extrapolation(groups, mode) -> dict:
    """Tests 3 and 4: xi W^2 / prediction -> 1 as W -> 0, for every E."""
    rows, fits = [], {}
    jobs = groups["extrap"]
    for E in sorted({j.params["E"] for j in jobs}):
        sel = sorted((j for j in jobs if j.params["E"] == E), key=lambda j: j.params["W"])
        for j in sel:
            W = j.params["W"]
            xi, xi_se = _xi(j, mode)
            ref = reference_xi(W, E)
            rows.append(dict(W=W, E=E, xi=xi, xi_se=xi_se, ratio=xi / ref, ratio_se=xi_se / ref,
                             ratio96=xi * W**2 / (96 * (1 - E**2 / 4))))
        pts = [r for r in rows if r["E"] == E and r["W"] in EXTRAP_W]
        if len(pts) >= 3:
            fits[E] = _extrapolate([p["W"] for p in pts], [p["ratio"] for p in pts],
                                   [p["ratio_se"] for p in pts])
    accept = {}
    for E, f in fits.items():
        best = f[f["used"]]
        accept[f"T3/4 E={E}"] = dict(verdict=_verdict(best["z"]), a=best["a"], a_se=best["a_se"],
                                     z=best["z"], model=f["used"], Q=best["Q"])
    if 0.0 in fits:
        best = fits[0.0][fits[0.0]["used"]]
        coeff, coeff_se = best["a"] * t1.KW_COEFF, best["a_se"] * t1.KW_COEFF
        accept["T4 E=0 above 96"] = dict(coeff=coeff, coeff_se=coeff_se,
                                         z_vs_96=(coeff - 96) / coeff_se,
                                         verdict="pass" if (coeff - 96) / coeff_se > 10 else "FAIL")
    return dict(rows=rows, fits={str(k): v for k, v in fits.items()}, accept=accept,
                failure=_failure_points(rows))


def _failure_points(rows) -> dict:
    """Smallest W (per E != 0) where the ratio leaves 1 by more than FAIL_DEV, and xi there."""
    out = {}
    for E in sorted({r["E"] for r in rows if r["E"] != 0}):
        bad = [r for r in sorted((r for r in rows if r["E"] == E), key=lambda r: r["W"])
               if abs(r["ratio"] - 1) > FAIL_DEV]
        if bad:
            out[str(E)] = dict(W=bad[0]["W"], xi=bad[0]["xi"], ratio=bad[0]["ratio"])
    return out


def analyze_sandbox(groups, mode) -> dict:
    """Replication of the doc's Appendix A protocol (no burn, N = 2e4, start (1, 0))."""
    doc = {0.0: (104.2, 0.1), 0.5: (89.1, 0.1), 1.0: (70.9, 0.1)}
    out = []
    for j in groups["sandbox"]:
        E = j.params["E"]
        xi, se = _xi(j, mode)
        d, d_se = doc[E]
        out.append(dict(E=E, xi=xi, xi_se=se, ratio=xi / reference_xi(1.0, E),
                        doc_xi=d, z_vs_doc=(xi - d) / math.hypot(se, d_se)))
    return {"rows": out}


def analyze_growth(groups, mode) -> dict:
    """Test 4b: separate the start-up transient from O(W^2) corrections.

    For each (W, E): gamma_inf from the window [burn, end] (burn = 10 xi); the
    transient constant C = <S(n)> - gamma_inf n at n = burn (where it has plateaued);
    then the predicted no-burn ratio at length N is ratio_inf * (1 - C / (gamma_inf N)).
    """
    out = []
    for j in groups["growth"]:
        W, E, burn, steps = (j.params[k] for k in ("W", "E", "burn", "steps"))
        arr = load(j, mode)
        cps, S = arr["checkpoints"], arr["S"]
        at = {int(c): i for i, c in enumerate(cps)}
        tail = steps - burn
        g_inf, g_inf_se = mean_se((S[at[steps]] - S[at[burn]]) / tail)
        ref = reference_xi(W, E)
        D = []
        for n in (int(c) for c in cps if 0 < c <= burn):
            m, s = mean_se(S[at[n]] - g_inf * n)
            D.append(dict(n=n, n_over_xi=n * g_inf, D=float(m), D_se=float(s)))
        C, C_se = mean_se(S[at[burn]] - g_inf * burn)
        table = []
        for N in (2_000, 5_000, 20_000, 100_000):
            row = dict(N=N, N_over_xi=N * g_inf)
            if N in at:
                g_nb, se_nb = mean_se(S[at[N]] / N)
                row.update(ratio_noburn=1 / g_nb / ref, ratio_noburn_se=se_nb / g_nb**2 / ref,
                           predicted_noburn=(1 / g_inf / ref) * (1 - C / (g_inf * N)))
            if burn + N in at:
                g_b, se_b = mean_se((S[at[burn + N]] - S[at[burn]]) / N)
                row.update(ratio_burn=1 / g_b / ref, ratio_burn_se=se_b / g_b**2 / ref)
            table.append(row)
        out.append(dict(W=W, E=E, burn=burn, ratio_inf=1 / g_inf / ref,
                        ratio_inf_se=g_inf_se / g_inf**2 / ref, C=float(C), C_se=float(C_se),
                        D=D, table=table))
    return {"rows": out}


def analyze_init(groups, mode) -> dict:
    """Test 2 on production statistics: chain-mean differences between starting vectors."""
    out = []
    for burn in sorted({j.params["burn"] for j in groups["init"]}):
        sel = sorted((j for j in groups["init"] if j.params["burn"] == burn),
                     key=lambda j: j.params["init"])
        g = [load(j, mode)["gamma_chains"] for j in sel]
        _, se = mean_se(g[0])
        diffs = [float((gi.mean() - g[0].mean()) / se) for gi in g[1:]]
        out.append(dict(burn=burn, max_abs_diff_over_se=max(abs(d) for d in diffs),
                        max_per_chain_diff=float(max(np.max(np.abs(gi - g[0])) for gi in g[1:])),
                        gamma=[float(gi.mean()) for gi in g], se=float(se)))
    verdict = "pass" if all(r["max_abs_diff_over_se"] < 3 for r in out) else "FAIL"
    return {"rows": out, "accept": {"T2 initial vector": dict(verdict=verdict)}}


def analyze_escan(groups, mode) -> dict:
    """Test 5: xi(E) at W = 1 against the parabola; symmetry; band-edge breakdown."""
    rows = []
    for j in sorted(groups["escan"], key=lambda j: j.params["E"]):
        E = j.params["E"]
        xi, se = _xi(j, mode)
        par = t1.xi_thouless(1.0, E) if abs(E) < 2 else float("nan")
        rows.append(dict(E=E, xi=xi, xi_se=se, parabola=par, ratio=xi / par if abs(E) < 2 else None))
    by_E = {r["E"]: r for r in rows}
    z = [(by_E[e]["xi"] - by_E[-e]["xi"]) / math.hypot(by_E[e]["xi_se"], by_E[-e]["xi_se"])
         for e in by_E if e > 0 and -e in by_E]
    sym = dict(n_pairs=len(z), chi2=float(np.sum(np.square(z))),
               Q=chi2_q(float(np.sum(np.square(z))), len(z)) if z else float("nan"))
    edge = [r for r in rows if r["ratio"] is not None and abs(r["E"]) >= 0.25
            and abs(r["ratio"] - 1) > FAIL_DEV]
    first = min(edge, key=lambda r: abs(r["E"])) if edge else None
    return dict(rows=rows, symmetry=sym, band_edge_failure=first)


def analyze_lnT(groups, mode, extrap_rows) -> dict:
    """Test 6: <ln T> vs -2L/xi and Var(ln T) vs 2|<ln T>|, xi measured (extrap grid)."""
    xi_meas = {(r["W"], r["E"]): (r["xi"], r["xi_se"]) for r in extrap_rows}
    rows = []
    for j in sorted(groups["lnT"], key=lambda j: (j.params["W"], j.params["L"])):
        W, E, L = j.params["W"], j.params["E"], j.params["L"]
        x = load(j, mode)["lnT"]
        n = len(x)
        m, var = x.mean(), x.var(ddof=1)
        m4 = np.mean((x - m) ** 4)
        se_m, se_v = math.sqrt(var / n), math.sqrt(max(m4 - var**2, 0) / n)
        xi, _ = xi_meas[(W, E)]
        rows.append(dict(W=W, E=E, L=L, L_over_xi=L / xi, mean=m, mean_se=se_m, var=var, var_se=se_v,
                         mean_ratio=m / (-2 * L / xi), mean_ratio_se=se_m / (2 * L / xi),
                         var_ratio=var / abs(m),
                         var_ratio_se=(var / abs(m)) * math.hypot(se_v / var, se_m / abs(m))))
    return {"rows": rows}


def analyze(mode: str) -> dict:
    """Run every Stage 1 analysis on cached results; save analysis.json."""
    groups = stage1_jobs(mode)
    ex = analyze_extrapolation(groups, mode)
    res = dict(extrapolation=ex, sandbox=analyze_sandbox(groups, mode),
               growth=analyze_growth(groups, mode), init=analyze_init(groups, mode),
               escan=analyze_escan(groups, mode), lnT=analyze_lnT(groups, mode, ex["rows"]))
    res["accept"] = {**ex["accept"], **res["init"]["accept"]}
    path = results_dir(mode) / STAGE / "analysis.json"
    path.write_text(json.dumps(res, indent=1, default=float))
    return res
