"""3D Anderson bar: Lyapunov spectrum of the transfer matrix with periodic QR.

Geometry and conventions (docs/analytics.tex Sec. 3.2, Eq. bar), t = 1:
  cross-section M x M sites, periodic in both transverse directions;
  eps i.i.d. uniform on [-W/2, W/2] on every site;
  psi_{n+1} = (H_perp,n - E) psi_n - psi_{n-1},
  H_perp,n  = diag(eps_n) - t_perp * (sum over the 4 in-plane neighbours).

A frame of k orthonormal vectors in the 2M^2-dimensional space (psi_n, psi_{n-1})
is propagated and re-orthonormalised by QR every n_qr steps. The running sum of
log|R_ii| divided by the number of propagation steps gives the k largest
exponents, in descending order once the frame has converged. With k = M^2 the
LAST column is the doc's gamma_1 (smallest positive exponent), so xi_M = 1/gamma[-1].

The random stream is consumed one block of block_steps planes at a time; a (n, M, M)
uniform draw is the same stream as n draws of (M, M), so n_qr and the block size
never change the disorder a run sees (tested).
"""
import json
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from .seeds import job_rng
from .stats import block_mean_se

# M = 2 would count the periodic bond twice and M = 1 is not a bar.
MIN_M = 3


# ---------------------------------------------------------------- one plane

def hop(psi: np.ndarray) -> np.ndarray:
    """Sum over the 4 in-plane neighbours, periodic in both transverse directions.

    In:  psi, shape (M, M, ...) (site x, site y, any trailing axes).
    Out: same shape.
    """
    return (np.roll(psi, 1, 0) + np.roll(psi, -1, 0)
            + np.roll(psi, 1, 1) + np.roll(psi, -1, 1))


def apply_h_perp(psi: np.ndarray, eps: np.ndarray, t_perp: float = 1.0) -> np.ndarray:
    """H_perp psi for one plane.

    In:  psi (M, M, k), k vectors on the plane; eps (M, M) on-site energies.
    Out: (M, M, k), diag(eps) psi - t_perp * hop(psi).
    """
    return eps[:, :, None] * psi - t_perp * hop(psi)


def transfer_step(cur: np.ndarray, prev: np.ndarray, eps: np.ndarray, E: float,
                  t_perp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """One step of Eq. bar: (psi_n, psi_{n-1}) -> (psi_{n+1}, psi_n).

    Shifting the on-site energies by -E turns H_perp into H_perp - E, so the
    physics lives in apply_h_perp only.
    """
    return apply_h_perp(cur, eps - E, t_perp) - prev, cur


def qr_renorm(cur: np.ndarray, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-orthonormalise the frame.

    In:  cur, prev (M, M, k): the two halves of k vectors in 2M^2 dimensions.
    Out: (cur, prev, log|R_ii|) with the halves of Q and the k log stretch factors.
    """
    M, _, k = cur.shape
    a = np.concatenate([cur.reshape(M * M, k), prev.reshape(M * M, k)])
    # scipy's economic QR was the fastest of numpy / scipy / raw LAPACK at M = 12
    # (profiled Nov 23: 98 vs 154 vs 92 us per step amortised; raw LAPACK is not
    # worth the extra code).
    q, r = scipy.linalg.qr(a, mode="economic", overwrite_a=True, check_finite=False)
    q = np.ascontiguousarray(q)
    return (q[:M * M].reshape(M, M, k), q[M * M:].reshape(M, M, k),
            np.log(np.abs(np.diag(r))))


# ---------------------------------------------------------------- run state

@dataclass
class BarState:
    """Everything needed to continue a bar run bit-for-bit.

    steps counts every propagation step (burn-in included); only steps after the
    burn-in are recorded, in blocks of block_steps. logsum holds the recorded
    sum of log|R_ii| for all k columns; block_low holds the per-block sums for the
    last n_keep columns (the smallest exponents), which is all the errors need.
    """
    M: int
    W: float
    E: float
    t_perp: float
    n_qr: int
    block_steps: int
    n_keep: int
    cur: np.ndarray
    prev: np.ndarray
    rng: np.random.Generator
    logsum: np.ndarray
    block_low: list = field(default_factory=list)
    steps: int = 0
    burn_steps: int = 0

    @property
    def k(self) -> int:
        return self.cur.shape[2]

    @property
    def n_blocks(self) -> int:
        return len(self.block_low)

    @property
    def recorded_steps(self) -> int:
        return self.n_blocks * self.block_steps


def advance(state: BarState, n_blocks: int, record: bool = True) -> BarState:
    """Propagate n_blocks blocks of block_steps planes, QR every n_qr steps.

    In:  state (modified in place and returned); record=False discards the blocks
         (burn-in): the frame moves but no exponent sums are kept.
    """
    M, k, bs, nq = state.M, state.k, state.block_steps, state.n_qr
    for _ in range(n_blocks):
        eps = state.rng.uniform(-state.W / 2, state.W / 2, size=(bs, M, M))
        acc = np.zeros(k)
        cur, prev = state.cur, state.prev
        for i in range(0, bs, nq):
            for e in eps[i:i + nq]:
                cur, prev = transfer_step(cur, prev, e, state.E, state.t_perp)
            cur, prev, logr = qr_renorm(cur, prev)
            acc += logr
        state.cur, state.prev = cur, prev
        state.steps += bs
        if record:
            state.logsum += acc
            state.block_low.append(acc[k - state.n_keep:].copy())
        else:
            state.burn_steps += bs
    return state


def generic_frame(M: int, k: int) -> np.ndarray:
    """A fixed, generic orthonormal start frame, shape (2M^2, k).

    Why not the identity: its leading columns are sites of one row, and for a
    symmetric (clean) bar their span misses some leading transverse modes exactly,
    so QR cannot order them (seen at M = 5, 6, E = 7: exact exponents in the wrong
    columns). A Gaussian frame overlaps every mode. It has its own stream, keyed by
    (M, k) only, so it never touches the disorder stream and is the same for all jobs.
    """
    g = job_rng("bar_frame", {"M": M, "k": k}).standard_normal((2 * M * M, k))
    return np.linalg.qr(g)[0]


def init_bar(M: int, W: float, E: float, seed, *, n_qr: int = 10, block_steps: int = 600,
             burn_blocks: int = 4, k: int | None = None, n_keep: int = 4,
             t_perp: float = 1.0, frame: np.ndarray | None = None) -> BarState:
    """Start a bar run and discard the burn-in.

    In:  M (>= 3), W, E; seed (anything np.random.default_rng accepts);
         n_qr steps between QRs; block_steps per error block (a multiple of n_qr);
         burn_blocks blocks discarded while the frame converges;
         k vectors (default M^2, which reaches gamma_1); n_keep smallest columns
         whose per-block sums are kept for error bars; frame, an orthonormal
         (2M^2, k) start (default generic_frame; tests pass the identity).
    Out: BarState after burn_blocks * block_steps steps, nothing recorded yet.
    """
    if M < MIN_M:
        raise ValueError(f"M must be >= {MIN_M}")
    k = M * M if k is None else int(k)
    if not 1 <= k <= 2 * M * M:
        raise ValueError(f"k must be in [1, 2M^2 = {2 * M * M}]")
    if block_steps % n_qr:
        raise ValueError("block_steps must be a multiple of n_qr")
    n_keep = min(int(n_keep), k)
    frame = generic_frame(M, k) if frame is None else np.asarray(frame, dtype=float)
    if frame.shape != (2 * M * M, k):
        raise ValueError(f"frame must have shape {(2 * M * M, k)}")
    state = BarState(M=M, W=float(W), E=float(E), t_perp=float(t_perp), n_qr=int(n_qr),
                     block_steps=int(block_steps), n_keep=n_keep,
                     cur=frame[:M * M].reshape(M, M, k).copy(),
                     prev=frame[M * M:].reshape(M, M, k).copy(),
                     rng=np.random.default_rng(seed), logsum=np.zeros(k))
    return advance(state, burn_blocks, record=False)


# ---------------------------------------------------------------- estimates

def exponents(state: BarState) -> np.ndarray:
    """All k exponents, in QR column order (descending once converged)."""
    if state.n_blocks == 0:
        raise ValueError("nothing recorded yet")
    return state.logsum / state.recorded_steps


def low_exponents_se(state: BarState) -> tuple[np.ndarray, np.ndarray]:
    """The last n_keep exponents and their block-averaged standard errors."""
    return block_mean_se(np.asarray(state.block_low), state.block_steps)


def gamma_min(state: BarState) -> tuple[float, float]:
    """(gamma_1, se): the last column, i.e. the smallest positive exponent when k = M^2."""
    g, se = low_exponents_se(state)
    return float(g[-1]), float(se[-1])


def lambda_from_gamma(gamma: float, se: float, M: int) -> tuple[float, float]:
    """Lambda_M = xi_M / M = 1 / (M gamma) and its error (first order in se/gamma)."""
    lam = 1.0 / (M * gamma)
    return lam, lam * se / gamma


def run_to_precision(state: BarState, target_rel_err: float, min_blocks: int,
                     max_blocks: int) -> bool:
    """Extend the run until se(gamma_1) <= target_rel_err * gamma_1.

    Records at least min_blocks blocks (so the error estimate itself is reliable)
    and at most max_blocks. Out: True if the target was reached, False if the run
    hit max_blocks first (the caller must report it, not quietly accept it).
    """
    if state.n_blocks < min_blocks:
        advance(state, min_blocks - state.n_blocks)
    while True:
        g, se = gamma_min(state)
        if se <= target_rel_err * g:
            return True
        if state.n_blocks >= max_blocks:
            return False
        advance(state, 1)


# ---------------------------------------------------------------- persistence

def state_to_arrays(state: BarState) -> dict:
    """Arrays that let restore_state continue the run bit-for-bit."""
    config = dict(M=state.M, W=state.W, E=state.E, t_perp=state.t_perp, n_qr=state.n_qr,
                  block_steps=state.block_steps, n_keep=state.n_keep,
                  steps=state.steps, burn_steps=state.burn_steps)
    return {"cur": state.cur, "prev": state.prev, "logsum": state.logsum,
            "block_low": np.asarray(state.block_low).reshape(-1, state.n_keep),
            "rng_state": np.array(json.dumps(state.rng.bit_generator.state)),
            "state_config": np.array(json.dumps(config))}


def restore_state(arrays: dict) -> BarState:
    """Inverse of state_to_arrays."""
    c = json.loads(str(arrays["state_config"]))
    bitgen = np.random.PCG64()
    bitgen.state = json.loads(str(arrays["rng_state"]))
    return BarState(M=c["M"], W=c["W"], E=c["E"], t_perp=c["t_perp"], n_qr=c["n_qr"],
                    block_steps=c["block_steps"], n_keep=c["n_keep"],
                    cur=np.array(arrays["cur"]), prev=np.array(arrays["prev"]),
                    rng=np.random.Generator(bitgen), logsum=np.array(arrays["logsum"]),
                    block_low=[row.copy() for row in np.asarray(arrays["block_low"])],
                    steps=c["steps"], burn_steps=c["burn_steps"])


# ---------------------------------------------------------------- known answers

def clean_bar_exponents(M: int, E: float, t_perp: float = 1.0) -> np.ndarray:
    """Exact exponents of the clean bar (W = 0), one per transverse mode, descending.

    Mode q = 2 pi (nx, ny) / M has plane energy e_q = -2 t_perp (cos qx + cos qy) and
    obeys phi_{n+1} = (e_q - E) phi_n - phi_{n-1}; it grows at arccosh(|e_q - E| / 2)
    when |e_q - E| > 2 (evanescent) and not at all otherwise (propagating).
    """
    q = 2 * np.pi * np.arange(M) / M
    e_q = -2 * t_perp * (np.cos(q)[:, None] + np.cos(q)[None, :])
    x = np.abs(e_q.ravel() - E) / 2
    g = np.where(x > 1, np.arccosh(np.maximum(x, 1.0)), 0.0)
    return np.sort(g)[::-1]
