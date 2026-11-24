"""Acceptance check A3 at production size (pytest -m slow).

GOE matrices the size of the largest planned cube (14^3 = 2744), same central 10 % window,
must give <r~> = 0.5307 within 3 sigma. The fast test uses n = 400.
"""
import numpy as np
import pytest

from anderson import levels3d as lv

pytestmark = pytest.mark.slow


def test_goe_reference_production_size():
    rng = np.random.default_rng(4)
    m = np.array([np.nanmean(lv.r_tilde(lv.central(lv.goe_levels(2744, rng), 0.10)))
                  for _ in range(40)])
    mean, se = m.mean(), m.std(ddof=1) / np.sqrt(len(m))
    print(f"GOE n=2744, 10% window: {mean:.4f} +- {se:.4f} (40 samples)")
    assert abs(mean - lv.GOE_R) < 3 * se
