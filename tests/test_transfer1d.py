"""Fast unit tests for anderson/transfer1d.py (known answers only)."""
import numpy as np
import pytest

from anderson import transfer1d as t1


def _eigvec_condition(E):
    """Condition number of the clean transfer matrix's eigenvector matrix."""
    k = t1.wavenumber(E)
    S = np.array([[np.exp(1j * k), np.exp(-1j * k)], [1.0, 1.0]])
    return np.linalg.cond(S)


# ---------------------------------------------------------------- Lyapunov exponent

@pytest.mark.parametrize("E", [-1.9, -1.0, 0.0, 0.5, 1.5])
def test_clean_chain_has_zero_lyapunov_exponent(E):
    # Stage 1 test 1. With W = 0, v_n = S D^n S^-1 v_0 and |D| = 1, so
    # |ln(|v_n|/|v_0|)| <= ln cond(S) exactly: gamma is 0 up to a bounded O(1/N) term.
    bound = np.log(_eigvec_condition(E)) + 1e-9
    for N in (1_000, 100_000):
        g = t1.lyapunov_1d_chains(0.0, E, N, 4, seed=0)
        assert np.all(np.abs(g) * N <= bound)


INITS = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.3, -0.7)]


def test_result_independent_of_initial_vector_per_chain():
    # Stage 1 test 2 (exact form). Same disorder, different starting vectors. A chain
    # forgets its start as e^{-2 S_burn}, where S_burn is its OWN growth during burn.
    # S_burn fluctuates (variance ~ gamma * burn), so per-chain agreement needs the
    # slowest chain to converge: burn = 50 xi gives min(2 S_burn) ~ 60 over 200 chains.
    # (First version used burn = 10 xi and the mean rate; worst chain then had
    # 2 S_burn = 8.6 and differed by 1.5e-5. That was a test-design error.)
    kw = dict(W=1.0, E=0.5, N=2_000, n_chains=200, seed=7, burn=4_500)
    g = [t1.lyapunov_1d_chains(**kw, init=v) for v in INITS]
    for gi in g[1:]:
        assert np.max(np.abs(gi - g[0])) < 1e-12


def test_mean_independent_of_initial_vector_after_short_burn():
    # The quantity we actually report (mean over chains) is insensitive already at
    # burn = 10 xi: differences far below one standard error.
    kw = dict(W=1.0, E=0.5, N=2_000, n_chains=200, seed=7, burn=900)
    g = [t1.lyapunov_1d_chains(**kw, init=v) for v in INITS]
    se = g[0].std(ddof=1) / np.sqrt(len(g[0]))
    for gi in g[1:]:
        assert abs(gi.mean() - g[0].mean()) < 0.01 * se


def test_chunking_does_not_change_the_stream(monkeypatch):
    a = t1.log_growth(1.0, 0.3, 500, 64, seed=3, checkpoints=[0, 100, 500])
    monkeypatch.setattr(t1, "_CHUNK_DOUBLES", 64 * 7)      # 7 steps per chunk
    b = t1.log_growth(1.0, 0.3, 500, 64, seed=3, checkpoints=[0, 100, 500])
    assert np.array_equal(a, b)


def test_burn_window_equals_checkpoint_difference():
    g = t1.lyapunov_1d_chains(1.0, 0.5, 300, 16, seed=5, burn=200)
    S = t1.log_growth(1.0, 0.5, 500, 16, seed=5, checkpoints=[100, 200, 500])
    assert np.array_equal(g, (S[2] - S[1]) / 300)


def test_seed_reproducibility():
    a = t1.lyapunov_1d_chains(1.0, 0.5, 200, 8, seed=11)
    assert np.array_equal(a, t1.lyapunov_1d_chains(1.0, 0.5, 200, 8, seed=11))
    assert not np.array_equal(a, t1.lyapunov_1d_chains(1.0, 0.5, 200, 8, seed=12))


def test_band_centre_anomaly_is_visible_at_low_precision():
    # Failure-mode check from the brief: at E = 0, xi W^2 must sit near 105, clearly
    # above 96. A value near 96 would mean the k = pi/2 resonance is not sampled.
    # ~1% precision here; the 9.4% gap is ~9 sigma.
    g, se = t1.lyapunov_1d(1.0, 0.0, N=20_000, n_chains=1_000, seed=1, burn=1_000)
    coeff = 1.0 / g                      # xi W^2 with W = 1
    assert se / g < 0.015
    assert coeff > 96 * 1.05


def test_thouless_value_at_generic_energy_low_precision():
    g, se = t1.lyapunov_1d(1.0, 0.7, N=20_000, n_chains=1_000, seed=2, burn=1_000)
    assert 1.0 / g == pytest.approx(t1.xi_thouless(1.0, 0.7), rel=0.05)


# ---------------------------------------------------------------- transmission

def test_wavenumber_convention():
    for E in (-1.5, 0.0, 0.5, 1.9):
        assert -2 * np.cos(t1.wavenumber(E)) == pytest.approx(E)
    with pytest.raises(ValueError):
        t1.wavenumber(2.0)


@pytest.mark.parametrize("E", [-1.2, 0.0, 0.5, 1.7])
def test_clean_segment_transmits_fully(E):
    lnT = t1.ln_transmission_from_product(t1.transfer_product(np.zeros((37, 3)), E), E)
    assert np.max(np.abs(lnT)) < 1e-12


@pytest.mark.parametrize("E,V,pos", [(0.5, 0.8, 0), (0.5, 2.0, 5), (-1.3, 0.4, 3), (0.0, 1.0, 9)])
def test_single_impurity_transmission(E, V, pos):
    # Known answer for one site of energy V in a clean chain: T = 4 sin^2 k / (4 sin^2 k + V^2).
    eps = np.zeros((10, 1))
    eps[pos, 0] = V
    lnT = t1.ln_transmission_from_product(t1.transfer_product(eps, E), E)[0]
    s2 = np.sin(t1.wavenumber(E)) ** 2
    assert lnT == pytest.approx(np.log(4 * s2 / (4 * s2 + V**2)), abs=1e-12)


def test_transfer_product_is_unimodular_and_conserves_flux():
    rng = np.random.default_rng(0)
    eps = rng.uniform(-1, 1, size=(50, 20))
    P = t1.transfer_product(eps, 0.5)
    assert np.allclose(np.linalg.det(P), 1.0, atol=1e-9)
    k = t1.wavenumber(0.5)
    S = np.array([[np.exp(1j * k), np.exp(-1j * k)], [1.0, 1.0]])
    M = np.linalg.solve(S, P @ S)
    # Time reversal: |M11| = |M22|; current conservation: |M22|^2 - |M21|^2 = 1.
    assert np.allclose(np.abs(M[:, 0, 0]), np.abs(M[:, 1, 1]), rtol=1e-9)
    assert np.allclose(np.abs(M[:, 1, 1]) ** 2 - np.abs(M[:, 1, 0]) ** 2, 1.0, rtol=1e-8)


def test_sampled_transmission_matches_explicit_product():
    # ln_transmission_samples draws sites in chunks; must equal the explicit product
    # built from the same stream.
    W, E, L, n = 1.0, 0.5, 40, 25
    lnT = t1.ln_transmission_samples(W, E, L, n, seed=4)
    eps = np.random.default_rng(4).uniform(-W / 2, W / 2, size=(L, n))
    ref = t1.ln_transmission_from_product(t1.transfer_product(eps, E), E)
    assert np.allclose(lnT, ref, rtol=0, atol=1e-12)
