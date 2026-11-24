"""Known-answer tests for the Stage 4 kernel (acceptance criteria A1-A4, fast versions)."""
import numpy as np
import pytest

from anderson import levels3d as lv


def _mean_se_over_samples(levels_fn, n_samples, frac, seed):
    """Mean r~ per sample (the independent unit) and its SE over samples."""
    rng = np.random.default_rng(seed)
    m = np.array([np.nanmean(lv.r_tilde(lv.central(levels_fn(rng), frac))) for _ in range(n_samples)])
    return m.mean(), m.std(ddof=1) / np.sqrt(n_samples)


# --- A1: structure -----------------------------------------------------------
@pytest.mark.parametrize("L", [3, 4, 5])
def test_hamiltonian_symmetric_six_neighbours(L):
    H = lv.hamiltonian(L, np.zeros(L ** 3))
    assert abs(H - H.T).max() == 0
    # Every site has exactly six -1 bonds (periodic wrap, no double counting for L >= 3).
    off = H.toarray()
    assert np.all((off == -1).sum(axis=1) == 6)
    assert np.allclose(off.sum(axis=1), -6)


def test_hamiltonian_rejects_l2():
    with pytest.raises(ValueError):
        lv.hamiltonian(2, np.zeros(8))


def test_wrap_bond_present():
    # Site (x=L-1) must hop to (x=0) along each axis: the periodic bond.
    L = 4
    H = lv.hamiltonian(L, np.zeros(L ** 3)).toarray()
    for step in (1, L, L * L):
        assert H[(L - 1) * step, 0] == -1


def test_diagonal_is_eps_with_uniform_variance():
    L, W = 6, 16.0
    rng = np.random.default_rng(1)
    eps = rng.uniform(-W / 2, W / 2, L ** 3)
    H = lv.hamiltonian(L, eps)
    assert np.array_equal(H.diagonal(), eps)
    # Variance W^2/12 within 3 sigma (sigma of a sample variance of a uniform: sqrt(4/5) W^2/12 / sqrt(n)).
    var = eps.var(ddof=1)
    sig = W ** 2 / 12 * np.sqrt(0.8 / eps.size)
    assert abs(var - W ** 2 / 12) < 3 * sig


# --- A2: clean spectrum ------------------------------------------------------
@pytest.mark.parametrize("L", [3, 4, 7])
def test_clean_spectrum_matches_analytic(L):
    ev = np.linalg.eigvalsh(lv.hamiltonian(L, np.zeros(L ** 3)).toarray())
    assert np.max(np.abs(ev - lv.clean_spectrum(L))) < 1e-10


def test_degenerate_pair_gives_nan_not_number():
    assert np.isnan(lv.r_tilde(np.array([0.0, 0.0, 0.0]))[0])


def test_r_tilde_definition():
    # Spacings 1 and 3: r~ = 1/3 whichever comes first.
    assert lv.r_tilde(np.array([0.0, 1.0, 4.0]))[0] == pytest.approx(1 / 3)
    assert lv.r_tilde(np.array([0.0, 3.0, 4.0]))[0] == pytest.approx(1 / 3)


def test_central_window_is_centred():
    ev = np.arange(100.0)
    w = lv.central(ev, 0.10)
    assert len(w) == 10 and w[0] == 45 and w[-1] == 54


# --- A3/A4: random-matrix limits (fast sizes; production-size A3 is in the slow suite) ---
def test_goe_reference_fast():
    m, se = _mean_se_over_samples(lambda r: lv.goe_levels(400, r), 300, 0.5, seed=2)
    assert abs(m - lv.GOE_R) < 3 * se, (m, se)


def test_poisson_reference():
    m, se = _mean_se_over_samples(lambda r: lv.poisson_levels(2744, r), 300, 0.10, seed=3)
    assert abs(m - lv.POISSON_R) < 3 * se, (m, se)


def test_goe_and_poisson_are_resolved():
    # The test above must be able to fail: the GOE mean is many SE from Poisson.
    m, se = _mean_se_over_samples(lambda r: lv.goe_levels(400, r), 300, 0.5, seed=2)
    assert (m - lv.POISSON_R) / se > 30


def test_realisation_r_reproducible():
    a = lv.realisation_r(5, 16.0, np.random.default_rng(9))
    b = lv.realisation_r(5, 16.0, np.random.default_rng(9))
    assert a == b
