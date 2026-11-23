"""1D Anderson chain: Lyapunov exponent and finite-length transmission.

Conventions (docs/analytics.tex, Sec. 2), t = 1:
  eps_n i.i.d. uniform on [-W/2, W/2]
  psi_{n+1} = (eps_n - E) psi_n - psi_{n-1}          (Eq. recursion)
  E = -2 cos k with 0 < k < pi inside the band        (Sec. 2.1)
  xi = 1/gamma, gamma = growth rate of the AMPLITUDE  (Eq. xigamma)
"""
import numpy as np

from .stats import mean_se

THOULESS_COEFF = 96.0   # Eq. thouless: xi W^2 -> 96 (1 - E^2/4) as W -> 0, E != 0
KW_COEFF = 105.045      # Eq. KW: xi W^2 -> 105.045 at E = 0 (quoted from Kappus & Wegner)

# Random numbers are drawn in (steps, chains) chunks of at most this many doubles
# (32 MB). A (c, n) draw yields the same stream as c successive size-n draws, so
# the chunk size changes memory use only, never the result (tested).
_CHUNK_DOUBLES = 1 << 22


def xi_thouless(W: float, E: float) -> float:
    """Weak-disorder localization length 96 (1 - E^2/4) / W^2 (Eq. thouless)."""
    return THOULESS_COEFF * (1.0 - E**2 / 4.0) / W**2


def xi_kappus_wegner(W: float) -> float:
    """Band-centre localization length 105.045 / W^2 (Eq. KW)."""
    return KW_COEFF / W**2


def wavenumber(E: float) -> float:
    """k in (0, pi) with E = -2 cos k; only defined inside the band |E| < 2."""
    if not abs(E) < 2:
        raise ValueError(f"E = {E} is outside the band")
    return float(np.arccos(-E / 2.0))


def _initial_vectors(init, n_chains: int) -> tuple[np.ndarray, np.ndarray]:
    """(psi_1, psi_0) for every chain, normalised. None -> (1, 0), as in the doc's sandbox."""
    v = np.array([1.0, 0.0]) if init is None else np.asarray(init, dtype=float)
    v = np.broadcast_to(v.reshape(2, -1), (2, n_chains)).astype(float)
    nrm = np.hypot(v[0], v[1])
    if np.any(nrm == 0):
        raise ValueError("initial vector must be non-zero")
    return v[0] / nrm, v[1] / nrm


def log_growth(W: float, E: float, n_steps: int, n_chains: int, seed,
               checkpoints, init=None) -> np.ndarray:
    """Cumulative log-growth of the vector (psi_{n+1}, psi_n), for many chains at once.

    In:  W, E; n_steps transfer steps; n_chains independent chains; seed (anything
         np.random.default_rng accepts); checkpoints, sorted ints in [0, n_steps];
         init, the starting (psi_1, psi_0): shape (2,) or (2, n_chains), default (1, 0).
    Out: S, shape (len(checkpoints), n_chains), S[j] = ln(|v_{c_j}| / |v_0|).
         The vector is renormalised every step and the logs are summed, so nothing
         overflows. gamma over a window [a, b] is (S(b) - S(a)) / (b - a).
    """
    cps = np.asarray(checkpoints, dtype=np.int64)
    if cps.ndim != 1 or np.any(np.diff(cps) <= 0) or cps[0] < 0 or cps[-1] > n_steps:
        raise ValueError("checkpoints must be strictly increasing ints in [0, n_steps]")
    rng = np.random.default_rng(seed)
    p, q = _initial_vectors(init, n_chains)          # p = psi_n, q = psi_{n-1}
    acc = np.zeros(n_chains)
    out = np.empty((len(cps), n_chains))
    ci = 0
    if cps[0] == 0:
        out[0] = acc
        ci = 1
    chunk = max(1, _CHUNK_DOUBLES // n_chains)
    step = 0
    while step < n_steps:
        eps = rng.uniform(-W / 2, W / 2, size=(min(chunk, n_steps - step), n_chains))
        for row in eps:
            p, q = (row - E) * p - q, p
            nrm = np.hypot(p, q)
            acc += np.log(nrm)
            p /= nrm
            q /= nrm
            step += 1
            if ci < len(cps) and cps[ci] == step:
                out[ci] = acc
                ci += 1
    return out


def lyapunov_1d_chains(W: float, E: float, N: int, n_chains: int, seed,
                       burn: int = 0, init=None) -> np.ndarray:
    """Per-chain gamma from N measured steps after `burn` discarded steps.

    Out: array (n_chains,). Chains are independent, so they are the error unit.
    """
    S = log_growth(W, E, burn + N, n_chains, seed, [burn, burn + N], init)
    return (S[1] - S[0]) / N


def lyapunov_1d(W: float, E: float, N: int, n_chains: int, seed,
                burn: int = 0, init=None) -> tuple[float, float]:
    """(gamma, standard error across chains). See lyapunov_1d_chains."""
    g, se = mean_se(lyapunov_1d_chains(W, E, N, n_chains, seed, burn, init))
    return float(g), float(se)


# ------------------------------------------------------------------ transmission

def _apply_sites(abcd, eps_rows, E):
    """Left-multiply the running products [[a, b], [c, d]] by T_n for each row of eps.

    T_n = [[eps_n - E, -1], [1, 0]] (Eq. T), so T_n @ P = [[x a - c, x b - d], [a, b]].
    """
    a, b, c, d = abcd
    for row in eps_rows:
        x = row - E
        a, b, c, d = x * a - c, x * b - d, a, b
    return a, b, c, d


def transfer_product(eps: np.ndarray, E: float) -> np.ndarray:
    """Pi_L = T_L ... T_1 for explicit site energies.

    In:  eps, shape (L, S): site-major, S samples. E.
    Out: array (S, 2, 2), mapping (psi_1, psi_0) to (psi_{L+1}, psi_L).
    """
    eps = np.asarray(eps, dtype=float)
    one, zero = np.ones(eps.shape[1]), np.zeros(eps.shape[1])
    a, b, c, d = _apply_sites((one, zero, zero, one), eps, E)
    return np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)


def ln_transmission_from_product(P: np.ndarray, E: float) -> np.ndarray:
    """ln T of a disordered segment between clean leads, from its transfer product.

    Convention: leads have eps = 0 at the same E = -2 cos k. In a lead
    psi_n = A e^{ikn} + B e^{-ikn}, and e^{ikn} moves right (group velocity
    dE/dk = 2 sin k > 0). With S = [[e^{ik}, e^{-ik}], [1, 1]],
    (psi_1, psi_0) = S (A_L, B_L) and (psi_{L+1}, psi_L) = S diag(e^{ikL}, e^{-ikL}) (A_R, B_R).
    For a wave incident from the left, (tau, 0) = M (1, r) with M = S^-1 P S up to
    phases, so tau = det M / M_22 = 1/M_22 and T = 1/|M_22|^2.
    Out: ln T per sample (P has shape (S, 2, 2)).
    """
    k = wavenumber(E)
    S = np.array([[np.exp(1j * k), np.exp(-1j * k)], [1.0, 1.0]])
    M = np.linalg.solve(S, P @ S)            # S^-1 P S for every sample
    return -2.0 * np.log(np.abs(M[..., 1, 1]))


def ln_transmission_samples(W: float, E: float, L: int, n_samples: int, seed) -> np.ndarray:
    """ln T for n_samples independent chains of length L (clean-lead convention).

    Sites are drawn in (sites, samples) chunks, so memory stays bounded for long L.
    Valid while L/xi stays below about 300 (entries of Pi grow like e^{L/xi}).
    """
    rng = np.random.default_rng(seed)
    one, zero = np.ones(n_samples), np.zeros(n_samples)
    abcd = (one, zero, zero, one)
    chunk = max(1, _CHUNK_DOUBLES // n_samples)
    done = 0
    while done < L:
        rows = min(chunk, L - done)
        abcd = _apply_sites(abcd, rng.uniform(-W / 2, W / 2, size=(rows, n_samples)), E)
        done += rows
    a, b, c, d = abcd
    P = np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)
    return ln_transmission_from_product(P, E)
