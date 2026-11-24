"""Acceptance tests for the bar kernel at production-like sizes (pytest -m slow, ~1-2 min).

These gate the production run: the QR interval, the brief's W = 8 / W = 24 trend,
and the block error model against replica scatter.
"""
import math

import pytest

from anderson import bar3d as b3
from anderson import stage2
from anderson.stats import chi2_q, weighted_mean

pytestmark = pytest.mark.slow

NQR_TOL = 1e-8          # pre-registered in the plan


def _gamma_min(M, W, n_qr, seed=1234, blocks=10):
    s = b3.init_bar(M, W, 0.0, seed, n_qr=n_qr, block_steps=600, burn_blocks=4)
    b3.advance(s, blocks)
    return b3.exponents(s)[-1]


@pytest.mark.parametrize("M", [8, 12])
def test_qr_interval_rule_selects_production_value(M):
    # Brief/plan test 6: with identical disorder, take the largest n_qr <= 15 whose
    # gamma_1 matches n_qr = 5 to 1e-8 at W = 8, 16.5, 24 (M = 8 and 12 together).
    # Nov 23 result: n_qr = 10 misses by 1.1e-7 at M = 12, W = 16.5, so the rule
    # gives 5; this test fails if N_QR is raised without new evidence.
    rel = {}
    for W in (8.0, 16.5, 24.0):
        ref = _gamma_min(M, W, 5)
        for n in (10, 15):
            rel[(W, n)] = abs(_gamma_min(M, W, n) - ref) / ref
        # The reference itself: n_qr = 5 against the finer n_qr = 2.
        assert abs(ref - _gamma_min(M, W, 2)) / ref < NQR_TOL
    passing = [n for n in (10, 15) if all(rel[(W, n)] <= NQR_TOL for W in (8.0, 16.5, 24.0))]
    if M == 12:
        assert stage2.N_QR == max(passing, default=5)
    else:
        assert stage2.N_QR <= max(passing, default=5)


def test_lambda_grows_with_M_in_metal_and_falls_in_insulator():
    # Brief test 4: Lambda_M increases with M at W = 8 and decreases at W = 24.
    # Pre-registered: every consecutive difference has the predicted sign at > 3 sigma.
    Ms = (4, 6, 8, 10)
    for W, sign in ((8.0, +1), (24.0, -1)):
        lam = []
        for M in Ms:
            s = b3.init_bar(M, W, 0.0, 40 + M, n_qr=stage2.N_QR)
            assert b3.run_to_precision(s, 0.02, min_blocks=20, max_blocks=400)
            lam.append(b3.lambda_from_gamma(*b3.gamma_min(s), M))
        for (l1, s1), (l2, s2) in zip(lam[:-1], lam[1:]):
            assert sign * (l2 - l1) / math.hypot(s1, s2) > 3, (W, lam)


def test_block_errors_match_replica_scatter():
    # Plan test 8: 16 independent replicas of fixed length; their scatter about the
    # weighted mean must be consistent with the block SEs (two-sided chi2 test).
    vals, ses = [], []
    for r in range(16):
        s = b3.init_bar(6, 16.5, 0.0, 1000 + r, n_qr=stage2.N_QR)
        b3.advance(s, 40)
        g, se = b3.gamma_min(s)
        vals.append(g), ses.append(se)
    _, _, chi2, dof = weighted_mean(vals, ses)
    Q = chi2_q(chi2, dof)
    assert 0.005 <= Q <= 0.995, (chi2, dof, Q)
