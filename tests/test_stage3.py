"""Tests for Stage 3 (anderson/stage3.py)."""
import numpy as np

from anderson import stage3


def _fake_rates(rng):
    return {(M, W): rng.normal(1 / (M * 0.6), 0.01, size=400)
            for M in (4, 6) for W in (15.0, 16.0)}


def test_bootstrap_se_matches_analytic_and_is_reproducible():
    rates = _fake_rates(np.random.default_rng(1))
    keys, d1 = stage3.bootstrap_lambda(rates, 1500)
    _, d2 = stage3.bootstrap_lambda(rates, 1500)
    assert np.array_equal(d1, d2)                      # fixed seed
    ana = stage3.analytic_lambda(rates, keys)
    ratio = d1.std(axis=0, ddof=1) / ana[:, 1]
    assert np.all(np.abs(ratio - 1) < 0.08)            # ~4 x the 1.8 % noise of the ratio
    assert np.allclose(d1.mean(axis=0), ana[:, 0], atol=3 * ana[:, 1])


def test_bootstrap_points_are_independent():
    # Points come from independent jobs, so their draws must be uncorrelated.
    keys, d = stage3.bootstrap_lambda(_fake_rates(np.random.default_rng(2)), 2000)
    c = np.corrcoef(d.T)
    assert np.abs(c[~np.eye(len(keys), dtype=bool)]).max() < 0.1


# ---------------------------------------------------------------- step 2: crossings

def _toy_curves(Ws, wc=16.5, lc=0.58, ma=4, mb=10, nu=1.57):
    """Lambda_M = lc + A (wc - W) M^(1/nu) + B (wc - W)^2 M^(2/nu): crosses at wc exactly."""
    def lam(M):
        x = (wc - Ws) * M ** (1 / nu)
        return lc + 0.05 * x - 0.004 * x**2
    return lam(ma), lam(mb)


def test_crossing_recovers_known_crossing_and_its_error():
    Ws = np.arange(14.0, 19.001, 0.25)
    la, lb = _toy_curves(Ws)
    se = np.full_like(Ws, 0.002)
    rng = np.random.default_rng(3)
    da = la + rng.normal(0, 0.002, size=(300, Ws.size))
    db = lb + rng.normal(0, 0.002, size=(300, Ws.size))
    r = stage3.crossing_with_errors(Ws, (la, lb), (se, se), da, db, 16.4, npts=9, deg=2)
    assert abs(r["W_x"] - 16.5) < 1e-6 and abs(r["Lambda_x"] - 0.58) < 1e-6   # noiseless
    # Noisy datasets: the spread of the draws is the error; its centre is unbiased.
    assert abs(np.nanmean(r["W_draws"]) - 16.5) < 3 * np.nanstd(r["W_draws"]) / np.sqrt(300)
    assert 0.0 < np.nanstd(r["W_draws"]) < 0.1


def test_window_stays_inside_grid_and_has_requested_size():
    Ws = np.arange(14.0, 19.001, 0.25)
    for w0 in (14.0, 16.5, 19.0):
        i = stage3._window_index(Ws, w0, 9)
        assert i.size == 9 and i.min() >= 0 and i.max() < Ws.size


def test_no_root_in_window_gives_nan_not_a_wrong_number():
    Ws = np.arange(14.0, 19.001, 0.25)
    la, _ = _toy_curves(Ws)
    se = np.full_like(Ws, 0.002)
    r = stage3.crossing_with_errors(Ws, (la, la + 0.3), (se, se), la[None], la[None] + 0.3,
                                    16.5, npts=9, deg=2)
    assert np.isnan(r["W_x"]) and np.all(np.isnan(r["W_draws"]))


# ---------------------------------------------------------------- step 3: slope method

def test_slope_recovers_known_power_law_exponent():
    # Lambda_M = lc + a (wc - W) M^(1/nu) exactly: slope = -a M^(1/nu).
    Ws = np.arange(14.0, 19.001, 0.25)
    Ms = np.arange(4, 13)
    nu, wc = 1.57, 16.46
    se = np.full_like(Ws, 0.002)
    rng = np.random.default_rng(5)
    s0, sd = [], []
    for M in Ms:
        lam = 0.58 + 0.05 * (wc - Ws) * M ** (1 / nu)
        d = lam + rng.normal(0, 0.002, size=(400, Ws.size))
        v, dd = stage3.slope_draws(Ws, (lam, se, d), wc, 9, 2)
        assert abs(v + 0.05 * M ** (1 / nu)) < 1e-9
        s0.append(v); sd.append(dd.std(ddof=1))
    f = stage3.loglog_fit(Ms, s0, sd)
    assert abs(f["inv_nu"] - 1 / nu) < 1e-9 and f["se"] > 0


def test_loglog_fit_error_is_calibrated():
    # Pulls of the fitted 1/nu on noisy synthetic slopes have sd ~ 1.
    rng = np.random.default_rng(6)
    Ms = np.arange(4, 13); true = 1 / 1.57; rel = 0.03
    pulls = []
    for _ in range(400):
        s = -0.05 * Ms**true * (1 + rng.normal(0, rel, Ms.size))
        f = stage3.loglog_fit(Ms, s, np.abs(s) * rel)
        pulls.append((f["inv_nu"] - true) / f["se"])
    assert abs(np.std(pulls) - 1) < 0.12 and abs(np.mean(pulls)) < 0.2


# ---------------------------------------------------------------- step 4: scaling fit

import pytest  # noqa: E402


def _layout():
    M = np.repeat(np.arange(4, 13), 21).astype(float)
    W = np.tile(np.arange(14.0, 19.001, 0.25), 9)
    return M, W, np.full(M.size, 0.003)


def test_fit_recovers_noiseless_truth_from_a_wrong_start():
    M, W, se = _layout()
    t = stage3.SYNTH_TRUTH
    lam = stage3.synthetic_dataset(M, W, np.zeros_like(se), np.random.default_rng(0))
    f = stage3.fit_scaling(M, W, lam, se, start=dict(wc=16.0, nu=1.2, y=-1.0, b=0.0))
    assert f["converged"] and f["chi2"] < 1e-8
    assert (abs(f["wc"] - t["wc"]) < 1e-4 and abs(f["nu"] - t["nu"]) < 1e-3
            and abs(f["y"] - t["y"]) < 1e-3 and abs(f["lam_c"] - t["a"][0]) < 1e-5)


def test_model_without_irrelevant_term_is_rejected_when_one_is_present():
    # The fit statistic must be able to say no: this is what makes Q meaningful later.
    M, W, se = _layout()
    lam = stage3.synthetic_dataset(M, W, se, np.random.default_rng(1))
    assert stage3.fit_scaling(M, W, lam, se, n_I=1)["Q"] > 0.01
    assert stage3.fit_scaling(M, W, lam, se, n_I=0)["Q"] < 1e-3


def test_fit_flags_a_parameter_on_its_bound():
    # Truth outside the allowed nu range (nu = 6 > 4): the fit must report it is stuck at the
    # bound, not hand back nu = 4 as if it were a result.
    M, W, se = _layout()
    truth = {**stage3.SYNTH_TRUTH, "nu": 6.0}
    lam = stage3.synthetic_dataset(M, W, np.zeros_like(se), np.random.default_rng(2), truth=truth)
    f = stage3.fit_scaling(M, W, lam, se)
    assert f["on_bound"] and not f["converged"]


@pytest.mark.slow
def test_fitter_is_unbiased_and_bootstrap_errors_cover_on_synthetic_data():
    M, W, se = _layout()
    v = stage3.validate_fitter(M, W, se, n_sets=200)
    for k in ("wc", "nu", "y"):
        assert abs(v[k]["pull_mean"]) < 0.3          # pre-registered bias limit
    c = stage3.validate_bootstrap_coverage(M, W, se, n_sets=60, n_boot=100)
    for k in ("wc", "nu", "y"):
        assert abs(c[k]["pull_mean"]) < 0.5 and 0.7 < c[k]["pull_sd"] < 1.4


def test_model_selection_picks_the_smallest_adequate_n_R_on_known_data():
    M, W, se = _layout()
    rng = np.random.default_rng(7)
    # Strong a_02 so n_R = 1 is clearly inadequate (with the default weak a_02 the rule
    # correctly keeps n_R = 1, which is adequate at Q = 0.13 on this layout).
    truth = {**stage3.SYNTH_TRUTH, "a": [0.58, -0.40, -0.60, 0.6, -0.3, 0.0]}
    lam = stage3.synthetic_dataset(M, W, se, rng, truth=truth)
    d = lam[None] + rng.normal(0, 1, size=(20, M.size)) * se
    r = stage3.select_and_bootstrap(M, W, lam, se, d)
    assert r["chosen"] == 2                                 # n_R = 1 rejected, 2 adequate
    assert r["models"][0]["Q"] < 1e-3 and r["result"]["boot"]["wc"]["sd"] > 0
