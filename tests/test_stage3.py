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
