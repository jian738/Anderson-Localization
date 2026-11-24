"""Known-answer tests for the 3D bar transfer matrix (anderson/bar3d.py)."""
import math

import numpy as np
import pytest

from anderson import bar3d as b3
from anderson import cache
from anderson import transfer1d as t1
from anderson.stats import block_mean_se

# ---------------------------------------------------------------- one plane

def _dense_h_perp(eps: np.ndarray, t_perp: float) -> np.ndarray:
    """Independent construction: explicit neighbour list, periodic, site index x*M + y."""
    M = eps.shape[0]
    H = np.diag(eps.ravel()).astype(float)
    for x in range(M):
        for y in range(M):
            i = x * M + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                H[i, ((x + dx) % M) * M + (y + dy) % M] -= t_perp
    return H


@pytest.mark.parametrize("M", [3, 4, 5])
@pytest.mark.parametrize("t_perp", [1.0, 0.7])
def test_apply_h_perp_matches_dense_matrix(M, t_perp):
    rng = np.random.default_rng(M)
    eps = rng.uniform(-3, 3, (M, M))
    psi = rng.standard_normal((M * M, 5))
    got = b3.apply_h_perp(psi.reshape(M, M, 5), eps, t_perp).reshape(M * M, 5)
    assert np.allclose(got, _dense_h_perp(eps, t_perp) @ psi, atol=1e-13)


def test_generic_frame_is_orthonormal_and_fixed():
    f = b3.generic_frame(4, 16)
    assert np.allclose(f.T @ f, np.eye(16), atol=1e-13)
    assert np.array_equal(f, b3.generic_frame(4, 16))


def test_input_validation():
    with pytest.raises(ValueError):
        b3.init_bar(2, 1.0, 0.0, 0)                       # M too small
    with pytest.raises(ValueError):
        b3.init_bar(3, 1.0, 0.0, 0, k=19)                 # k > 2M^2
    with pytest.raises(ValueError):
        b3.init_bar(3, 1.0, 0.0, 0, n_qr=7, block_steps=600)
    with pytest.raises(ValueError):
        b3.init_bar(3, 1.0, 0.0, 0, frame=np.eye(18, 8))     # wrong frame shape

# ---------------------------------------------------------------- clean bar

@pytest.mark.parametrize("M", [4, 5, 6])
def test_clean_bar_E7_full_spectrum(M):
    # Brief test 2. E = 7 lies outside the clean band (|E| <= 6), so every transverse
    # mode is evanescent and the spectrum is known exactly. After the burn-in the
    # frame has converged, so the recorded rate is exact up to rounding.
    # Regression (Nov 23): with an identity start, M = 5 and 6 gave the exact values
    # in the wrong columns; the comparison is column by column, so order is tested.
    s = b3.init_bar(M, 0.0, 7.0, 0, burn_blocks=4)
    b3.advance(s, 2)
    g = b3.exponents(s)
    assert np.max(np.abs(g - b3.clean_bar_exponents(M, 7.0))) < 1e-8
    if M % 2 == 0:
        assert g[-1] == pytest.approx(math.acosh(1.5), abs=1e-8)   # mode (pi, pi)
    else:
        assert g[-1] == pytest.approx(math.acosh((7 - 4 * math.cos(math.pi / M)) / 2), abs=1e-8)


def test_steps_count_planes_not_qr_intervals():
    # gamma is per propagation step: same answer for n_qr = 5 and 20 on the clean bar.
    a = b3.init_bar(4, 0.0, 7.0, 0, n_qr=5)
    b = b3.init_bar(4, 0.0, 7.0, 0, n_qr=20)
    b3.advance(a, 2), b3.advance(b, 2)
    assert np.allclose(b3.exponents(a), b3.exponents(b), atol=1e-12)
    assert b3.exponents(a)[-1] == pytest.approx(math.acosh(1.5), abs=1e-8)

# ---------------------------------------------------------------- decoupled channels

def _channel_rates(eps_all: np.ndarray, E: float, burn: int) -> np.ndarray:
    """Reference: each site column is its own 1D chain started at (1, 0), renormalised
    every step. eps_all (T, M, M) -> rate over steps [burn, T) for each of M^2 chains."""
    e = eps_all.reshape(eps_all.shape[0], -1)
    p, q = np.ones(e.shape[1]), np.zeros(e.shape[1])
    acc = np.zeros(e.shape[1])
    at_burn = None
    for n, row in enumerate(e):
        if n == burn:
            at_burn = acc.copy()
        p, q = (row - E) * p - q, p
        nrm = np.hypot(p, q)
        acc += np.log(nrm)
        p, q = p / nrm, q / nrm
    return (acc - at_burn) / (e.shape[0] - burn)


def test_decoupled_channels_are_independent_1d_chains():
    # Brief test 1. With t_perp = 0 the bar is M^2 separate chains. The identity
    # start puts one vector on each chain; their supports never overlap, so QR keeps
    # them exactly separate and each column must reproduce its own chain (same disorder).
    M, W, E, seed = 4, 5.0, 0.5, 11
    s = b3.init_bar(M, W, E, seed, t_perp=0.0, burn_blocks=4, n_keep=16,
                    frame=np.eye(2 * M * M, M * M))
    b3.advance(s, 20)
    T = s.steps
    eps_all = np.random.default_rng(seed).uniform(-W / 2, W / 2, size=(T, M, M))
    ref = _channel_rates(eps_all, E, s.burn_steps)
    assert np.allclose(b3.exponents(s), ref, rtol=1e-10, atol=0)
    # ...and their average agrees with the 1D module (independent disorder stream).
    g_bar, se_bar = ref.mean(), ref.std(ddof=1) / 4
    g_1d, se_1d = t1.lyapunov_1d(W, E, s.recorded_steps, 2000, 5, burn=s.burn_steps)
    assert abs(g_bar - g_1d) < 3 * math.hypot(se_bar, se_1d)

# ---------------------------------------------------------------- disordered bar

@pytest.mark.parametrize("M", [4, 5, 6])
def test_disordered_exponents_sorted_and_positive(M):
    # Brief test 3. QR orders the columns by growth rate; the smallest must be
    # clearly positive (no propagating channel in a disordered bar).
    s = b3.init_bar(M, 16.5, 0.0, 100 + M)
    b3.advance(s, 20)
    g = b3.exponents(s)
    g1, se = b3.gamma_min(s)
    assert np.all(np.diff(g) < 0)
    assert g1 == pytest.approx(g[-1], rel=1e-12) and g1 > 10 * se > 0


def test_symplectic_pairing_full_frame():
    # T_n is symplectic (det 1), so the 2M^2 exponents come in +- pairs and sum to 0.
    # The full frame includes decaying directions, whose spread grows as
    # exp(2 gamma_max n_qr): QR every step keeps that ratio below ~e^4.
    M = 3
    s = b3.init_bar(M, 16.5, 0.0, 7, k=2 * M * M, n_qr=1, n_keep=2 * M * M)
    b3.advance(s, 20)
    g = b3.exponents(s)
    assert abs(g.sum()) < 1e-10                      # log|det| = 0 exactly
    assert np.all(g[:M * M] > 0) and np.all(g[M * M:] < 0)
    blocks = np.asarray(s.block_low)
    for i in range(M * M):
        pair, se = block_mean_se(blocks[:, i] + blocks[:, -1 - i], s.block_steps)
        assert abs(pair) < 4 * se + 1e-12, (i, pair, se)

# ---------------------------------------------------------------- restart

def test_restart_is_bitwise_identical(tmp_path):
    # Brief: every stage restartable. A run split in two with a save/load in the
    # middle (rng state through JSON) must equal one continuous run exactly.
    one = b3.init_bar(4, 16.5, 0.0, 3)
    b3.advance(one, 7)
    two = b3.init_bar(4, 16.5, 0.0, 3)
    b3.advance(two, 3)
    path = tmp_path / "bar.npz"
    cache.save_result(path, b3.state_to_arrays(two), {"M": 4})
    two = b3.restore_state(cache.load_result(path)[0])
    b3.advance(two, 4)
    assert np.array_equal(one.cur, two.cur) and np.array_equal(one.prev, two.prev)
    assert np.array_equal(one.logsum, two.logsum)
    assert np.array_equal(np.asarray(one.block_low), np.asarray(two.block_low))
    assert one.rng.bit_generator.state == two.rng.bit_generator.state
    assert (one.steps, one.burn_steps) == (two.steps, two.burn_steps)


def test_run_to_precision_stops_at_target_or_reports():
    s = b3.init_bar(4, 16.5, 0.0, 9)
    assert b3.run_to_precision(s, 0.02, min_blocks=10, max_blocks=200)
    g, se = b3.gamma_min(s)
    assert se <= 0.02 * g and s.n_blocks >= 10
    t = b3.init_bar(4, 16.5, 0.0, 9)
    assert not b3.run_to_precision(t, 1e-6, min_blocks=3, max_blocks=5)
    assert t.n_blocks == 5
