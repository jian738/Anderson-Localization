"""Regression test: the suite runs with one BLAS thread.

Bug (2026-11-24): pytest plugins imported numpy before conftest.py set the thread variables,
so OpenBLAS used all 12 cores (224 s, 820 % CPU, starving a production run).
"""
import os

import conftest


def test_numpy_not_loaded_before_conftest():
    assert not conftest.NUMPY_PRELOADED, "a plugin imported numpy first: BLAS thread limit ignored"


def test_single_blas_thread_requested():
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
