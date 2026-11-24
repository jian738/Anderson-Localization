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
