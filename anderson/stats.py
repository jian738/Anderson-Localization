"""Small statistics helpers shared by every stage (one source of truth)."""
import numpy as np
from scipy import stats as _st


def mean_se(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error for INDEPENDENT samples along `axis` (ddof=1)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    if n < 2:
        raise ValueError("need at least 2 samples for a standard error")
    return x.mean(axis), x.std(axis=axis, ddof=1) / np.sqrt(n)


def block_mean_se(block_sums: np.ndarray, steps_per_block: int) -> tuple[np.ndarray, np.ndarray]:
    """Rate estimate and its error from equal-length blocks of a correlated series.

    In:  block_sums, shape (n_blocks, ...): sum of the per-step quantity in each block
         (e.g. sum of log|R_ii| over the QR intervals in the block);
         steps_per_block, the number of propagation steps per block.
    Out: (mean rate per step, standard error). The error treats block means as
         independent, which holds when blocks are much longer than the correlation
         length of the series (validated on an AR(1) process in tests/test_infra.py).
    """
    b = np.asarray(block_sums, dtype=float)
    nb = b.shape[0]
    if nb < 2:
        raise ValueError("need at least 2 blocks for a standard error")
    rates = b / steps_per_block
    return rates.mean(0), rates.std(axis=0, ddof=1) / np.sqrt(nb)


def weighted_mean(values, se) -> tuple[float, float, float, int]:
    """Inverse-variance weighted mean of independent estimates.

    Out: (mean, se of mean, chi2 of the values about the mean, dof = n - 1).
    """
    v = np.asarray(values, dtype=float)
    w = 1.0 / np.asarray(se, dtype=float) ** 2
    m = np.sum(w * v) / np.sum(w)
    chi2 = float(np.sum(w * (v - m) ** 2))
    return float(m), float(1 / np.sqrt(np.sum(w))), chi2, len(v) - 1


def chi2_q(chi2: float, dof: int) -> float:
    """Goodness of fit Q = P(chi2_dof >= chi2)."""
    return float(_st.chi2.sf(chi2, dof))
