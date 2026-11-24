"""Stage 3: crossings, slopes and corrections-to-scaling fits from the Stage 2 cache.

No new simulation: every number is computed from the cached Stage 2 job files.
Step 1: bootstrap of Lambda_M(W) over blocks.
Step 2: crossings of Lambda_M(W) and Lambda_M'(W) with bootstrap errors.
Step 3: slope method for 1/nu.  Steps 4-5: corrections-to-scaling fit and its validation.
"""
import json
import math

import numpy as np

from . import stage2
from .config import MASTER_SEED, results_dir
from .jobs import load
from .stats import block_mean_se, chi2_q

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


# ---------------------------------------------------------------- step 4/5: scaling fit

# Model of docs/analytics.tex Eq. (corr), Slevin-Ohtsuki form, with w = (W - W_c)/W_c
# (sign irrelevant to the fit; positive = insulating side here):
#   Lambda = sum_{i=0..n_I} sum_{j=0..n_R} a_ij chi_r^j M^{j/nu} (M^y)^i      (a_00 = Lambda_c)
#   chi_r = w + b w^2   (n_N = 2 orders; b is dropped when nonlinear = False)
# The irrelevant variable chi_i = c0 is absorbed in the a_i* (their normalisation is free).
# Parameters: W_c, nu, [y, if n_I > 0], [b], and the a_ij, which enter LINEARLY, so for given
# (W_c, nu, y, b) they are solved by weighted least squares (variable projection). Only the
# nonlinear parameters are searched; this removes the correlated-linear-parameter trouble
# that makes full nonlinear fits unstable.

def _basis(M, W, wc, nu, y, b, n_R, n_I):
    """Design matrix columns a_ij for the (M, W) points at given nonlinear parameters."""
    w = (W - wc) / wc
    chi = w + b * w**2
    cols = []
    for i in range(n_I + 1):
        for j in range(n_R + 1):
            cols.append(chi**j * M ** (j / nu) * M ** (y * i))
    return np.column_stack(cols)


def fit_scaling(M, W, lam, se, n_R=2, n_I=1, nonlinear=True, start=None):
    """Weighted fit of the corrections-to-scaling model.

    In:  M, W, lam, se: 1-D arrays of the points used; n_R relevant orders; n_I irrelevant
         orders (0 = no irrelevant variable); nonlinear: include b; start: (wc, nu, y, b).
    Out: dict(wc, nu, y, b, lam_c, chi2, dof, Q, converged, params), with y = nan if
         n_I = 0 and b = 0 if nonlinear is False. lam_c is a_00.
    Nonlinear parameters are bounded: nu in [0.5, 4], y in [-6, -0.05] (a positive or zero y
    would make the "irrelevant" term relevant), W_c in the data range. A fit that lands on a
    bound reports converged = False.
    """
    from scipy.optimize import least_squares
    M, W, lam, se = (np.asarray(a, float) for a in (M, W, lam, se))
    st = dict(wc=16.5, nu=1.5, y=-2.0, b=0.0)
    if start:
        st.update(start)
    names = ["wc", "nu"] + (["y"] if n_I else []) + (["b"] if nonlinear else [])
    lo = dict(wc=W.min(), nu=0.5, y=-6.0, b=-5.0)
    hi = dict(wc=W.max(), nu=4.0, y=-0.05, b=5.0)

    def unpack(p):
        d = dict(zip(names, p))
        return d["wc"], d["nu"], d.get("y", 0.0), d.get("b", 0.0)

    def solve(p):
        X = _basis(M, W, *unpack(p), n_R, n_I)
        Xw, yw = X / se[:, None], lam / se
        a = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        return a, yw - Xw @ a

    r = least_squares(lambda p: solve(p)[1], [st[n] for n in names],
                      bounds=([lo[n] for n in names], [hi[n] for n in names]), x_scale=1.0)
    a, res = solve(r.x)
    wc, nu, y, b = unpack(r.x)
    dof = len(M) - len(a) - len(names)
    chi2 = float(res @ res)
    on_bound = any(abs(v - lo[n]) < 1e-6 * (hi[n] - lo[n]) or abs(v - hi[n]) < 1e-6 * (hi[n] - lo[n])
                   for n, v in zip(names, r.x))
    # Covariance of the nonlinear parameters from the Jacobian of the PROJECTED residual
    # (it includes the response of the linear a_ij), so it is the marginal covariance.
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)
    except np.linalg.LinAlgError:
        cov = np.full((len(names),) * 2, np.nan)
    se_nl = dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None))))
    return dict(wc=float(wc), nu=float(nu), y=float(y) if n_I else float("nan"), b=float(b),
                se=se_nl, lam_c=float(a[0]), a=a.tolist(), chi2=chi2, dof=int(dof),
                Q=chi2_q(chi2, dof) if dof > 0 else float("nan"),
                converged=bool(r.success and not on_bound), on_bound=bool(on_bound),
                params=names, n_a=len(a))


# Truth for the synthetic validation: coefficients of the size seen in Stage 2 (slope at M = 4
# of -0.059/W fixes a_01 ~ -0.40, Lambda_c ~ 0.58) and literature-like exponents. This is a test
# fixture, not a result: the validation only asks whether the fitter returns what was put in.
SYNTH_TRUTH = dict(wc=16.5, nu=1.57, y=-2.5, b=0.1,
                   a=[0.58, -0.40, -0.10, 0.6, -0.3, 0.0])   # a_ij order: i outer, j inner


def synthetic_dataset(M, W, se, rng, truth=SYNTH_TRUTH, n_R=2, n_I=1):
    """Noiseless model values at (M, W) plus Gaussian noise of the given se."""
    X = _basis(np.asarray(M, float), np.asarray(W, float), truth["wc"], truth["nu"], truth["y"],
               truth["b"], n_R, n_I)
    return X @ np.array(truth["a"]) + rng.normal(0, 1, len(M)) * se


def validate_fitter(M, W, se, n_sets: int = 200, seed=(MASTER_SEED, 3, 4), truth=SYNTH_TRUTH,
                    truth_model=None, **model) -> dict:
    """Refit synthetic data sets with known truth; report bias and pull sd per parameter.

    In:  the real (M, W, se) layout, so noise and design match production; n_sets datasets;
         truth (default: the Stage 3 Lambda fixture) and truth_model = dict(n_R, n_I) that
         generated it (default n_R = 2, n_I = 1, the fixture's model, as before: the fitted
         model may differ from the generating one). Stage 4 passes an r~ fixture.
    Out: per parameter: mean and sd of (fit - truth)/se, fraction of fits not converged.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    tm = truth_model or dict(n_R=2, n_I=1)
    fits = []
    for _ in range(n_sets):
        lam = synthetic_dataset(M, W, se, rng, truth=truth, **tm)
        fits.append(fit_scaling(M, W, lam, se, **model))
    ok = [f for f in fits if f["converged"]]
    out = dict(n_sets=n_sets, frac_converged=len(ok) / n_sets,
               chi2_per_dof=float(np.mean([f["chi2"] / f["dof"] for f in fits])),
               mean_Q=float(np.mean([f["Q"] for f in fits])))
    for k in ("wc", "nu", "y"):
        if k == "y" and model.get("n_I", 1) == 0:
            continue
        z = np.array([(f[k] - truth[k]) / f["se"][k] for f in ok])
        out[k] = dict(pull_mean=float(z.mean()), pull_sd=float(z.std(ddof=1)),
                      fit_sd=float(np.std([f[k] for f in ok], ddof=1)),
                      mean_se=float(np.mean([f["se"][k] for f in ok])),
                      mean_fit=float(np.mean([f[k] for f in ok])))
    return out


def fit_bootstrap(M, W, lam, se, lam_draws, n_R=2, n_I=1, nonlinear=True, start=None) -> dict:
    """Refit every bootstrap dataset (same model, same weights) and summarise the spread.

    In:  M, W, lam, se as for fit_scaling; lam_draws, shape (B, n): bootstrap Lambda sets.
    Out: dict(fit, boot) with fit = fit_scaling on the data; boot[param] = dict(sd, lo, hi, n)
         where lo, hi are the 16th/84th percentiles (the Hessian error is NOT used).
         Refits start from the data fit, so the draws explore its neighbourhood. Draws that
         end on a bound are KEPT (at the bound value) and counted in n_bound: dropping them
         made the error of a weakly constrained y too small (synthetic test: pull sd 1.4
         instead of 1, with up to 21 % of draws dropped), because the flat direction is
         exactly where fits run to the bound.
    """
    fit = fit_scaling(M, W, lam, se, n_R, n_I, nonlinear, start)
    st = {k: fit[k] for k in ("wc", "nu", "y", "b") if fit[k] == fit[k]}
    refits = [fit_scaling(M, W, d, se, n_R, n_I, nonlinear, st) for d in lam_draws]
    boot = {}
    for k in fit["params"]:
        v = np.array([f[k] for f in refits])
        boot[k] = dict(sd=float(v.std(ddof=1)), lo=float(np.percentile(v, 16)),
                       hi=float(np.percentile(v, 84)), n=int(v.size))
    boot["n_bound"] = int(sum(f["on_bound"] for f in refits))
    return dict(fit=fit, boot=boot)


def validate_bootstrap_coverage(M, W, se, n_sets: int = 150, n_boot: int = 200,
                                seed=(MASTER_SEED, 3, 5), **model) -> dict:
    """Do bootstrap errors cover the truth at the stated rate on synthetic data?

    Each synthetic dataset gets bootstrap draws = its own values + Gaussian noise of the
    same se (the Gaussian counterpart of the block bootstrap, whose draws are the data
    resampled). Out: per parameter, pull sd and the fraction of datasets whose 68 %
    percentile interval contains the truth (expected 0.68).
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    z = {k: [] for k in ("wc", "nu", "y")}
    cover = {k: [] for k in z}
    for _ in range(n_sets):
        lam = synthetic_dataset(M, W, se, rng)
        d = lam[None] + rng.normal(0, 1, size=(n_boot, len(M))) * se[None]
        r = fit_bootstrap(M, W, lam, se, d, **model)
        for k in z:
            if k not in r["boot"]:
                continue
            b, t = r["boot"][k], SYNTH_TRUTH[k]
            z[k].append((r["fit"][k] - t) / b["sd"])
            cover[k].append(b["lo"] <= t <= b["hi"])
    return {k: dict(pull_mean=float(np.mean(v)), pull_sd=float(np.std(v, ddof=1)),
                    coverage68=float(np.mean(cover[k])), n=len(v)) for k, v in z.items() if v}


# ---------------------------------------------------------------- step 5/6: production fit + stability

Q_ADEQUATE = 0.05        # a model is adequate if Q >= this; fixed before the table was made
N_R_CHOICES = (1, 2, 3, 4)
START_GRID = [dict(wc=a, nu=b, y=c, b=0.0) for a in (16.0, 16.5, 17.0)
              for b in (1.0, 1.5, 2.5) for c in (-0.5, -2.0, -4.0)]


def fit_scaling_best(M, W, lam, se, **model) -> dict:
    """Best of 27 starts (lowest chi2 among fits that did not end on a bound; if all end on
    a bound, the lowest chi2 overall, flagged converged = False). The 27 starts were
    checked on the full data (81 starts, n_R = 2 and 3): all end in the same minimum, chi2 spread < 2 %."""
    fits = [fit_scaling(M, W, lam, se, start=st, **model) for st in START_GRID]
    ok = [f for f in fits if f["converged"]]
    return min(ok or fits, key=lambda f: f["chi2"])


def select_and_bootstrap(M, W, lam, se, lam_draws, n_I=1, nonlinear=True, n_R_choices=N_R_CHOICES):
    """Fit n_R = 1.. and keep the smallest adequate model (Q >= Q_ADEQUATE, converged).

    Out: dict(models=[fit for each n_R], chosen=n_R or None, result=fit_bootstrap output
    for the chosen model or None). Choosing n_R from the same data is a selection step:
    it is reported, and the stability table shows what each n_R would have given.
    """
    models = [dict(n_R=n, **{k: v for k, v in fit_scaling_best(M, W, lam, se, n_R=n, n_I=n_I,
                                                              nonlinear=nonlinear).items()
                              if k in ("wc", "nu", "y", "b", "lam_c", "chi2", "dof", "Q",
                                       "converged")}) for n in n_R_choices]
    adequate = [m for m in models if m["Q"] >= Q_ADEQUATE and m["converged"]]
    if not adequate:
        return dict(models=models, chosen=None, result=None)
    n = adequate[0]["n_R"]
    start = {k: adequate[0][k] for k in ("wc", "nu", "y", "b") if adequate[0][k] == adequate[0][k]}
    res = fit_bootstrap(M, W, lam, se, lam_draws, n_R=n, n_I=n_I, nonlinear=nonlinear, start=start)
    return dict(models=models, chosen=n, result=res)


def scaling_study(mode: str = "full", n_boot: int = 500) -> dict:
    """Production fit and stability table. Writes results/{mode}/stage3/scaling.json.

    Each row is a data selection / model family; within each, the smallest adequate n_R is
    used (rule in select_and_bootstrap). Rows: all data; lowest M; odd/even M; W window; no
    irrelevant term; no nonlinear term b.
    """
    keys, draws, ana, col, Ms, Ws = _setup(mode, n_boot)
    M = np.array([k[0] for k in keys], float)
    W = np.array([k[1] for k in keys], float)
    rows = {"all data (M 4-12, W 14-19)": {}}
    for m0 in (5, 6, 7):
        rows[f"M >= {m0}"] = dict(m=M >= m0)
    rows["even M only"] = dict(m=M % 2 == 0)
    rows["odd M only"] = dict(m=M % 2 == 1)
    rows["W 15-18"] = dict(m=(W >= 15) & (W <= 18))
    rows["W 15.5-17.5"] = dict(m=(W >= 15.5) & (W <= 17.5))
    rows["no irrelevant term (all data)"] = dict(n_I=0)
    rows["no irrelevant term (W 15.5-17.5)"] = dict(m=(W >= 15.5) & (W <= 17.5), n_I=0)
    rows["no nonlinear b (all data)"] = dict(nonlinear=False)
    table = {}
    for name, cfg in rows.items():
        m = cfg.get("m", np.ones(len(M), bool))
        table[name] = select_and_bootstrap(
            M[m], W[m], ana[m, 0], ana[m, 1], draws[:, m],
            n_I=cfg.get("n_I", 1), nonlinear=cfg.get("nonlinear", True))
        table[name]["n_points"] = int(m.sum())
    out = dict(mode=mode, n_boot=n_boot, q_adequate=Q_ADEQUATE, table=table)
    path = results_dir(mode) / "stage3" / "scaling.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    return out


def collapse_data(M, W, lam, se, fit: dict, n_R: int, n_I: int = 1) -> dict:
    """Points of the data collapse for a fitted model.

    Out: x = chi_r M^(1/nu); y = Lambda minus the irrelevant (i >= 1) terms; the master
    curve sum_j a_0j x^j on a grid; and the residuals (y - master)/se. If the model is right
    the points of all M fall on the master curve.
    """
    M, W, lam, se = (np.asarray(v, float) for v in (M, W, lam, se))
    w = (W - fit["wc"]) / fit["wc"]
    chi = w + fit["b"] * w**2
    x = chi * M ** (1 / fit["nu"])
    X = _basis(M, W, fit["wc"], fit["nu"], fit["y"] if n_I else 0.0, fit["b"], n_R, n_I)
    a = np.asarray(fit["a"])
    y = lam - X[:, n_R + 1:] @ a[n_R + 1:]
    master = lambda xx: sum(a[j] * xx**j for j in range(n_R + 1))
    xs = np.linspace(x.min(), x.max(), 200)
    return dict(M=M.tolist(), W=W.tolist(), x=x.tolist(), y=y.tolist(), se=se.tolist(),
                x_master=xs.tolist(), y_master=master(xs).tolist(),
                resid=((y - master(x)) / se).tolist())


def analyze(mode: str = "full", n_boot: int = 500) -> dict:
    """Run every Stage 3 analysis from the Stage 2 cache and write results/{mode}/stage3/.

    Out: dict(crossings, slope, scaling, collapse). Bootstrap sizes: 2000 draws for
    crossings and slopes (cheap, linear), n_boot for the refitted scaling model.
    """
    cr = crossings(mode)
    sl = slope_study(mode)
    sc = scaling_study(mode, n_boot)
    keys, draws, ana, col, Ms, Ws = _setup(mode, 10)
    M = np.array([k[0] for k in keys], float)
    W = np.array([k[1] for k in keys], float)
    main = sc["table"]["all data (M 4-12, W 14-19)"]
    cd = None
    if main["chosen"]:
        cd = collapse_data(M, W, ana[:, 0], ana[:, 1], main["result"]["fit"], main["chosen"])
    res = dict(mode=mode, crossings=cr, slope=sl, scaling=sc, collapse=cd)
    path = results_dir(mode) / "stage3" / "analysis.json"
    path.write_text(json.dumps(res, default=float))
    return res


def load_analysis(mode: str = "full") -> dict:
    """Read the analysis written by analyze(); raises if it has not been run."""
    path = results_dir(mode) / "stage3" / "analysis.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m anderson.run stage3` first")
    return json.loads(path.read_text())
