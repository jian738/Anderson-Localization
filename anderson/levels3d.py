"""Stage 4 kernel: Anderson Hamiltonian on an L^3 cube and the spacing-ratio statistic.

Periodic boundary conditions (docs/analytics.tex Sec. 6). The independent unit is one
disorder realisation: r values from neighbouring levels of one matrix are correlated
(they share a spacing), so only the per-realisation mean is treated as one sample.
"""
import numpy as np
import scipy.sparse as sp

POISSON_R = 2 * np.log(2) - 1   # exact, analytics Sec. 6
GOE_R = 0.5307                  # large-N value quoted from Atas et al. 2013


def hamiltonian(L: int, eps: np.ndarray) -> sp.csr_matrix:
    """Sparse Anderson Hamiltonian, hopping t = 1, periodic in all three directions.

    In:  L >= 3 (for L = 2 the +1 and -1 neighbours coincide and the bond would be
         double-counted); eps, on-site energies of length L^3, site index x + L y + L^2 z.
    Out: (L^3, L^3) symmetric CSR matrix, -1 on each nearest-neighbour bond.
    """
    if L < 3:
        raise ValueError("L must be >= 3 for periodic boundaries")
    n = L ** 3
    idx = np.arange(n).reshape(L, L, L)          # [z, y, x]
    rows, cols = [], []
    for axis in range(3):
        nb = np.roll(idx, -1, axis=axis)
        rows.append(idx.ravel())
        cols.append(nb.ravel())
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    hop = sp.coo_matrix((-np.ones(r.size), (r, c)), shape=(n, n))
    return (hop + hop.T + sp.diags(np.asarray(eps, float))).tocsr()


def clean_spectrum(L: int) -> np.ndarray:
    """Exact W = 0 eigenvalues -2 sum_a cos(2 pi n_a / L), sorted."""
    k = 2 * np.pi * np.arange(L) / L
    c = np.cos(k)
    return np.sort(-2 * (c[:, None, None] + c[None, :, None] + c[None, None, :]).ravel())


def central(evals: np.ndarray, frac: float) -> np.ndarray:
    """The central fraction `frac` of a sorted spectrum, by count (at least 3 levels).

    By count rather than by energy so every L and W contributes a fixed share of its
    levels; the density is symmetric about E = 0 on average, so the window is centred there.
    """
    n = len(evals)
    k = max(3, int(round(frac * n)))
    lo = (n - k) // 2
    return evals[lo:lo + k]


def r_tilde(levels: np.ndarray) -> np.ndarray:
    """r~_n = min(s_n, s_{n-1}) / max(s_n, s_{n-1}) for consecutive sorted levels.

    In:  sorted levels (length >= 3). Out: array of length len - 2. A pair of zero
    spacings (exact degeneracy) gives nan rather than a false 0 or 1.
    """
    s = np.diff(levels)
    a, b = s[1:], s[:-1]
    hi = np.maximum(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hi > 0, np.minimum(a, b) / hi, np.nan)


def realisation_r(L: int, W: float, rng: np.random.Generator, fracs=(0.10, 0.05)) -> dict:
    """One disorder realisation: mean r~ in each central window.

    Out: {frac: (mean r~, number of r~ values)}. Eigenvalues by dense eigvalsh
    (exact; affordable up to L ~ 16).
    """
    eps = rng.uniform(-W / 2, W / 2, L ** 3)
    ev = np.linalg.eigvalsh(hamiltonian(L, eps).toarray())
    out = {}
    for f in fracs:
        r = r_tilde(central(ev, f))
        out[f] = (float(np.nanmean(r)), int(np.isfinite(r).sum()))
    return out


def goe_levels(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted eigenvalues of an n x n GOE matrix (off-diagonal variance half the diagonal)."""
    a = rng.standard_normal((n, n))
    return np.linalg.eigvalsh((a + a.T) / 2)


def poisson_levels(n: int, rng: np.random.Generator) -> np.ndarray:
    """n sorted independent uniform levels (Poisson process on an interval)."""
    return np.sort(rng.uniform(0, 1, n))
