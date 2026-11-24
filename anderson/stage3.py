"""Stage 3: crossings, slopes and corrections-to-scaling fits from the Stage 2 cache.

No new simulation: every number is computed from the cached Stage 2 job files.
Step 1: bootstrap of Lambda_M(W) over blocks.
Step 2: crossings of Lambda_M(W) and Lambda_M'(W) with bootstrap errors.
"""
import json
import math

import numpy as np

from . import stage2
from .config import MASTER_SEED, results_dir
from .jobs import load
from .stats import block_mean_se

# Bootstrap stream is fixed and independent of the simulation seeds (different spawn key).
BOOT_SEED = (MASTER_SEED, 3, 1)


def point_rates(mode: str = "full") -> dict[tuple, np.ndarray]:
    """Per-block gamma_1 estimates for every (M, W), pooled over replicas.

    Out: {(M, W): 1-D array of block rates (per step)}. Pooling matches Stage 2's
    point_summary: replicas are equal-length independent runs, so their blocks form
    one sample of independent block means.
    """
    out = {}
    for (M, W), js in stage2.stage2_jobs(mode).items():
        low = [np.asarray(load(j, mode)["block_low"])[:, -1] for j in js]
        out[(M, W)] = np.concatenate(low) / stage2.BLOCK_STEPS
    return out


def bootstrap_lambda(rates: dict[tuple, np.ndarray], n_boot: int, seed=BOOT_SEED
                     ) -> tuple[list[tuple], np.ndarray]:
    """Bootstrap draws of Lambda_M = 1 / (M gamma_1) for every (M, W).

    In:  rates from point_rates; n_boot draws; seed.
    Out: (keys, draws) with draws of shape (n_boot, n_points). Within one draw each
         point is resampled independently (points come from independent jobs), and
         the same draw index is a full dataset to feed to a fit.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    keys = sorted(rates)
    draws = np.empty((n_boot, len(keys)))
    for k, (M, W) in enumerate(keys):
        r = rates[(M, W)]
        idx = rng.integers(0, r.size, size=(n_boot, r.size))
        draws[:, k] = 1.0 / (M * r[idx].mean(axis=1))
    return keys, draws


def analytic_lambda(rates: dict[tuple, np.ndarray], keys: list[tuple]) -> np.ndarray:
    """Stage 2's first-order Lambda and SE, shape (n_points, 2), for the same keys."""
    out = []
    for M, W in keys:
        g, se = block_mean_se(rates[(M, W)] * stage2.BLOCK_STEPS, stage2.BLOCK_STEPS)
        out.append((1.0 / (M * g), 1.0 / (M * g) * se / g))
    return np.array(out)


def check_bootstrap(mode: str = "full", n_boot: int = 2000) -> dict:
    """Step-1 acceptance: bootstrap SE vs the Stage 2 analytic SE, point by point."""
    rates = point_rates(mode)
    keys, draws = bootstrap_lambda(rates, n_boot)
    ana = analytic_lambda(rates, keys)
    ratio = draws.std(axis=0, ddof=1) / ana[:, 1]
    bias_z = (draws.mean(axis=0) - ana[:, 0]) / ana[:, 1]
    # Sampling noise of an SE ratio from n_boot draws is 1/sqrt(2 (n_boot-1)).
    return dict(n_points=len(keys), n_boot=n_boot,
                ratio_mean=float(ratio.mean()), ratio_min=float(ratio.min()),
                ratio_max=float(ratio.max()),
                frac_within_3pct=float(np.mean(np.abs(ratio - 1) < 0.03)),
                bias_z_max=float(np.abs(bias_z).max()),
                noise_of_ratio=float(1 / np.sqrt(2 * (n_boot - 1))))


def _setup(mode: str, n_boot: int):
    """Shared start of every Stage 3 analysis: bootstrap draws and data values on the grid.

    Out: keys (sorted (M, W)), draws (n_boot, n_points), ana (n_points, 2) = Lambda and
    its Stage 2 SE, col {key: column}, Ms (sizes), Ws (grid, ndarray).
    """
    rates = point_rates(mode)
    keys, draws = bootstrap_lambda(rates, n_boot)
    ana = analytic_lambda(rates, keys)
    col = {k: i for i, k in enumerate(keys)}
    Ms = sorted({M for M, _ in keys})
    Ws = np.array(sorted({W for _, W in keys}))
    return keys, draws, ana, col, Ms, Ws


# ---------------------------------------------------------------- step 2: crossings

# Window choices fixed before looking at the errors. Base: quadratic on 9 grid points
# (W +- 1). Variants test whether the answer depends on that choice.
BASE_WINDOW = dict(npts=9, deg=2)
VARIANTS = {"7pt quad": dict(npts=7, deg=2), "11pt quad": dict(npts=11, deg=2),
            "9pt cubic": dict(npts=9, deg=3)}


def _window_index(Ws: np.ndarray, w0: float, npts: int) -> np.ndarray:
    """Indices of the npts grid points centred on the grid point nearest w0, shifted
    inward at the edges so the window always has npts points."""
    c = int(np.argmin(np.abs(Ws - w0)))
    lo = min(max(c - npts // 2, 0), len(Ws) - npts)
    return np.arange(lo, lo + npts)


def _poly_operator(x: np.ndarray, se: np.ndarray, deg: int) -> np.ndarray:
    """Matrix H with coef = H @ y for the weighted polynomial fit (known errors se).
    Linear in y, so one operator serves the data and every bootstrap draw."""
    X = np.vander(x, deg + 1, increasing=True) / se[:, None]
    return np.linalg.pinv(X) / se[None, :]


def _root_near_centre(coef: np.ndarray, half_width: float) -> float:
    """Real root of the polynomial (increasing powers of x = W - w0) closest to 0 within
    +- half_width; NaN if none. A crossing outside the window is not a crossing we
    can measure with this window."""
    r = np.roots(coef[::-1])
    r = r[np.abs(r.imag) < 1e-9 * max(1.0, np.abs(r).max())].real
    r = r[np.abs(r) <= half_width]
    return float(r[np.argmin(np.abs(r))]) if r.size else float("nan")


def crossing_with_errors(Ws, lam, se, draws_a, draws_b, w0: float, npts: int, deg: int):
    """Crossing of two Lambda curves from local polynomial fits, with bootstrap draws.

    In:  Ws grid; lam, se = ((Lambda_a, Lambda_b), (se_a, se_b)) on the grid;
         draws_a, draws_b, shape (B, len(Ws)) bootstrap Lambda values; w0 the window
         centre (from the rough crossing of the DATA, held fixed across draws).
    Out: dict(W_x, Lambda_x, W_draws, L_draws, half_width). W_x, Lambda_x from the data;
         the draws give errors. Draws with no root in the window are NaN.
    """
    idx = _window_index(Ws, w0, npts)
    x = Ws[idx] - w0
    half = float(max(abs(x[0]), abs(x[-1])))
    Ha = _poly_operator(x, se[0][idx], deg)
    Hb = _poly_operator(x, se[1][idx], deg)

    def solve(ya, yb):
        ca, cb = Ha @ ya, Hb @ yb
        r = _root_near_centre(cb - ca, half)
        return r, (float(np.polyval(ca[::-1], r)) if r == r else float("nan"))

    r0, l0 = solve(lam[0][idx], lam[1][idx])
    out = [solve(da[idx], db[idx]) for da, db in zip(draws_a, draws_b)]
    rd, ld = (np.array(v) for v in zip(*out))
    return dict(W_x=w0 + r0, Lambda_x=l0, W_draws=w0 + rd, L_draws=ld, half_width=half)


def crossings(mode: str = "full", n_boot: int = 2000) -> dict:
    """All size-pair crossings, base window plus stability variants and the drift test.

    Out: dict with per-pair results (W_x, Lambda_x, their bootstrap SEs, fraction of
    failed draws, shift of each variant and of the Stage 2 rough value in units of the
    base SE) and the drift statistic. Writes results/{mode}/stage3/crossings.json.
    """
    keys, draws, ana, col, Ms, Ws = _setup(mode, n_boot)
    rows = [{"M": M, "W": W, "Lambda": ana[col[(M, W)], 0], "Lambda_se": ana[col[(M, W)], 1]}
            for M, W in keys]
    rough = {(c["M"], c["M2"]): c for c in stage2.rough_crossings(rows, Ms, list(Ws))}

    def curve(M):
        c = [col[(M, W)] for W in Ws]
        return ana[c, 0], ana[c, 1], draws[:, c]

    pairs, store = [], {}
    for i, a in enumerate(Ms):
        for b in Ms[i + 1:]:
            la, sa, da = curve(a)
            lb, sb, db = curve(b)
            w0 = rough[(a, b)]["W_x"]
            res = {name: crossing_with_errors(Ws, (la, lb), (sa, sb), da, db, w0, **cfg)
                   for name, cfg in {"base": BASE_WINDOW, **VARIANTS}.items()}
            store[(a, b)] = res
            base = res["base"]
            ok = np.isfinite(base["W_draws"])
            se_w = float(np.nanstd(base["W_draws"], ddof=1))
            pair = dict(M=a, M2=b, W_x=base["W_x"], W_se=se_w,
                        Lambda_x=base["Lambda_x"], L_se=float(np.nanstd(base["L_draws"], ddof=1)),
                        boot_bias_W_z=float((np.nanmean(base["W_draws"]) - base["W_x"]) / se_w),
                        frac_failed=float(1 - ok.mean()),
                        rough_shift_z=float((rough[(a, b)]["W_x"] - base["W_x"]) / se_w))
            for name in VARIANTS:
                v = res[name]
                pair[f"shift_z[{name}]"] = float((v["W_x"] - base["W_x"]) / se_w)
                # Paired draws share data, so sd of the difference is the honest error.
                d = v["W_draws"] - base["W_draws"]
                pair[f"shift_se[{name}]"] = float(np.nanstd(d, ddof=1))
            pairs.append(pair)

    def drift(p, q):
        """W_x(q) - W_x(p) for pairs that use disjoint sizes, so draws are independent."""
        d = store[q]["base"]["W_draws"] - store[p]["base"]["W_draws"]
        v = store[q]["base"]["W_x"] - store[p]["base"]["W_x"]
        return dict(pair_lo=p, pair_hi=q, diff=float(v), se=float(np.nanstd(d, ddof=1)),
                    z=float(v / np.nanstd(d, ddof=1)))

    med_W = float(np.median([p["W_x"] for p in pairs]))
    med_L = float(np.median([p["Lambda_x"] for p in pairs]))
    out = dict(mode=mode, n_boot=n_boot, base_window=BASE_WINDOW, variants=VARIANTS,
               pairs=pairs, median_W_x=med_W, median_Lambda_x=med_L,
               median_rough_W_x=float(np.median([c["W_x"] for c in rough.values()])),
               max_abs_shift_z={n: float(max(abs(p[f"shift_z[{n}]"]) for p in pairs)) for n in VARIANTS},
               max_abs_rough_shift_z=float(max(abs(p["rough_shift_z"]) for p in pairs)),
               drift=drift((4, 8), (6, 12)), drift_mid=drift((4, 8), (5, 10)))
    path = results_dir(mode) / "stage3" / "crossings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    return out


# ---------------------------------------------------------------- step 3: slope method

# Fixed before looking at the slopes: evaluate every curve's slope at one common W*,
# the median crossing from step 2 (16.465, rounded). Using the same W* for all M is what
# makes ln|slope| vs ln M a straight line of slope 1/nu; W* is NOT taken from the
# literature. Stability rows move it to 16.20 and 16.76 (SLOPE_WSTAR_VARIANTS).
SLOPE_WSTAR = 16.46
SLOPE_WSTAR_VARIANTS = (16.20, 16.46, 16.76)
NU_ONE_LOOP, NU_BENCHMARK = 1.0, 1.57   # the two hypotheses of the doc's slope test


def slope_draws(Ws, curves, w_star: float, npts: int, deg: int):
    """dLambda/dW at w_star from a local weighted polynomial, data and bootstrap draws.

    In:  Ws grid; curves = (lam, se, draws) on the grid; w_star; window npts, degree deg.
    Out: (slope from the data, slopes from the draws, shape (B,)).
    """
    lam, se, draws = curves
    idx = _window_index(Ws, w_star, npts)
    H = _poly_operator(Ws[idx] - w_star, se[idx], deg)
    return float((H @ lam[idx])[1]), (draws[:, idx] @ H.T)[:, 1]


def loglog_fit(Ms, s0, sd):
    """Weighted line ln|slope| = a + (1/nu) ln M. Out: dict(inv_nu, se, chi2, dof, Q).
    Errors on ln|slope| are sd/|slope| from the bootstrap; sizes are independent jobs."""
    from .stats import weighted_linear_fit
    Ms, s0, sd = np.asarray(Ms, float), np.asarray(s0, float), np.asarray(sd, float)
    f = weighted_linear_fit(np.column_stack([np.ones_like(Ms), np.log(Ms)]),
                            np.log(np.abs(s0)), sd / np.abs(s0))
    return dict(inv_nu=float(f["coef"][1]), se=float(np.sqrt(f["cov"][1, 1])),
                chi2=f["chi2"], dof=f["dof"], Q=f["Q"])


def slope_exponent(mode: str = "full", n_boot: int = 2000, w_star: float = SLOPE_WSTAR,
                   npts: int = BASE_WINDOW["npts"], deg: int = BASE_WINDOW["deg"],
                   Ms_use=None) -> dict:
    """Slope of Lambda_M(W) at w_star for each M, and the exponent 1/nu from the log-log fit.

    Out: dict(M, slope, slope_se, fit, nu, nu_se, z_one_loop, z_benchmark, boot_sd_inv_nu).
    """
    keys, draws, ana, col, Ms, Ws = _setup(mode, n_boot)
    use = [M for M in Ms if Ms_use is None or M in Ms_use]
    s0, sd, sdraw = [], [], []
    for M in use:
        c = [col[(M, W)] for W in Ws]
        v, d = slope_draws(Ws, (ana[c, 0], ana[c, 1], draws[:, c]), w_star, npts, deg)
        s0.append(v); sd.append(float(d.std(ddof=1))); sdraw.append(d)
    s0, sd = np.array(s0), np.array(sd)
    fit = loglog_fit(use, s0, sd)
    # Refit every bootstrap dataset with the same weights: an error that does not rely on
    # the linearised cov; also catches slopes whose sign flips in some draws.
    sdraw = np.array(sdraw)                               # (n_M, B)
    ok = np.all(sdraw < 0, axis=0)
    lnM = np.log(np.array(use, float))
    X = np.column_stack([np.ones_like(lnM), lnM]); w = (np.abs(s0) / sd) ** 2
    A = np.linalg.inv(X.T @ (X * w[:, None])) @ (X * w[:, None]).T
    inv_nu_d = (A @ np.log(np.abs(sdraw[:, ok])))[1]
    inv, se = fit["inv_nu"], fit["se"]
    nu = 1 / inv
    return dict(w_star=w_star, npts=npts, deg=deg, M=use, slope=s0.tolist(), slope_se=sd.tolist(),
                slope_all_negative=bool(np.all(s0 < 0)), frac_draws_ok=float(ok.mean()),
                fit=fit, boot_sd_inv_nu=float(inv_nu_d.std(ddof=1)),
                nu=nu, nu_se=nu**2 * se,
                z_one_loop=(inv - 1 / NU_ONE_LOOP) / se, z_benchmark=(inv - 1 / NU_BENCHMARK) / se)


def slope_study(mode: str = "full", n_boot: int = 2000) -> dict:
    """Slope-method result plus its stability table. Writes results/{mode}/stage3/slope.json."""
    Ms_all = list(range(4, 13))
    variants = {"base (M 4-12)": dict()}
    for m0 in (5, 6, 7):
        variants[f"M >= {m0}"] = dict(Ms_use=[M for M in Ms_all if M >= m0])
    variants["even M only"] = dict(Ms_use=[M for M in Ms_all if M % 2 == 0])
    variants["odd M only"] = dict(Ms_use=[M for M in Ms_all if M % 2 == 1])
    for ws in SLOPE_WSTAR_VARIANTS:
        if ws != SLOPE_WSTAR:
            variants[f"W* = {ws}"] = dict(w_star=ws)
    for name, cfg in VARIANTS.items():
        variants[f"window {name}"] = dict(**cfg)
    table = {n: slope_exponent(mode, n_boot, **c) for n, c in variants.items()}
    out = dict(mode=mode, n_boot=n_boot, table=table)
    path = results_dir(mode) / "stage3" / "slope.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    return out
