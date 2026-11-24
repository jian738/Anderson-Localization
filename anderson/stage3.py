"""Stage 3: crossings, slopes and corrections-to-scaling fits from the Stage 2 cache.

No new simulation: every number is computed from the cached Stage 2 job files.
Step 1 (this section): bootstrap of Lambda_M(W) over blocks.
"""
import numpy as np

from . import stage2
from .config import MASTER_SEED
from .jobs import load
from .stats import block_mean_se

# Bootstrap stream is fixed and independent of the simulation seeds (different spawn key).
BOOT_SEED = (MASTER_SEED, 3, 1)


def point_rates(mode: str = "full") -> dict[tuple, np.ndarray]:
    """Per-block gamma_1 estimates for every (M, W), pooled over replicas.

    Out: {(M, W): 1-D array of block rates (per step)}. Pooling matches Stage 2's
    point_summary: replicas are equal-length independent runs, so their blocks form
    one sample of independent block means.
    """
    out = {}
    for (M, W), js in stage2.stage2_jobs(mode).items():
        low = [np.asarray(load(j, mode)["block_low"])[:, -1] for j in js]
        out[(M, W)] = np.concatenate(low) / stage2.BLOCK_STEPS
    return out


def bootstrap_lambda(rates: dict[tuple, np.ndarray], n_boot: int, seed=BOOT_SEED
                     ) -> tuple[list[tuple], np.ndarray]:
    """Bootstrap draws of Lambda_M = 1 / (M gamma_1) for every (M, W).

    In:  rates from point_rates; n_boot draws; seed.
    Out: (keys, draws) with draws of shape (n_boot, n_points). Within one draw each
         point is resampled independently (points come from independent jobs), and
         the same draw index is a full dataset to feed to a fit.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    keys = sorted(rates)
    draws = np.empty((n_boot, len(keys)))
    for k, (M, W) in enumerate(keys):
        r = rates[(M, W)]
        idx = rng.integers(0, r.size, size=(n_boot, r.size))
        draws[:, k] = 1.0 / (M * r[idx].mean(axis=1))
    return keys, draws


def analytic_lambda(rates: dict[tuple, np.ndarray], keys: list[tuple]) -> np.ndarray:
    """Stage 2's first-order Lambda and SE, shape (n_points, 2), for the same keys."""
    out = []
    for M, W in keys:
        g, se = block_mean_se(rates[(M, W)] * stage2.BLOCK_STEPS, stage2.BLOCK_STEPS)
        out.append((1.0 / (M * g), 1.0 / (M * g) * se / g))
    return np.array(out)


def check_bootstrap(mode: str = "full", n_boot: int = 2000) -> dict:
    """Step-1 acceptance: bootstrap SE vs the Stage 2 analytic SE, point by point."""
    rates = point_rates(mode)
    keys, draws = bootstrap_lambda(rates, n_boot)
    ana = analytic_lambda(rates, keys)
    ratio = draws.std(axis=0, ddof=1) / ana[:, 1]
    bias_z = (draws.mean(axis=0) - ana[:, 0]) / ana[:, 1]
    # Sampling noise of an SE ratio from n_boot draws is 1/sqrt(2 (n_boot-1)).
    return dict(n_points=len(keys), n_boot=n_boot,
                ratio_mean=float(ratio.mean()), ratio_min=float(ratio.min()),
                ratio_max=float(ratio.max()),
                frac_within_3pct=float(np.mean(np.abs(ratio - 1) < 0.03)),
                bias_z_max=float(np.abs(bias_z).max()),
                noise_of_ratio=float(1 / np.sqrt(2 * (n_boot - 1))))
