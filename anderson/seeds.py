"""Reproducible per-job random streams.

Each job gets SeedSequence(MASTER_SEED, spawn_key=key), where key is built from the
job's kind and parameters. This is the same mechanism SeedSequence.spawn() uses
(spawn() just sets spawn_key=(i,)), but keyed by parameters, not list position:
adding a W value to a grid never changes the stream of an existing job, so cached
results stay valid.
"""
import zlib

import numpy as np

from .config import MASTER_SEED

# Parameters are resolved to 1e-3. Finer values would map to the same key as a
# neighbour, so encode_param refuses them instead of silently colliding.
PARAM_SCALE = 1000


def encode_param(x: float) -> int:
    """Map a real parameter to a unique non-negative int.

    In:  x, an int or float that is a multiple of 1/PARAM_SCALE (e.g. W=16.25, E=-0.5).
    Out: zig-zag code of round(x*PARAM_SCALE) (0,-1,1,-2,... -> 0,1,2,3,...), because
         spawn_key entries must be non-negative.
    """
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"seed parameters must be numbers, got {type(x).__name__}")
    scaled = float(x) * PARAM_SCALE
    n = round(scaled)
    if abs(scaled - n) > 1e-6:
        raise ValueError(f"parameter {x} is not a multiple of 1/{PARAM_SCALE}")
    return 2 * n if n >= 0 else -2 * n - 1


def job_key(kind: str, params: dict) -> tuple[int, ...]:
    """Spawn key for a job.

    In:  kind, a job type such as 'lyap1d' (different kinds never share streams);
         params, a dict of numeric parameters including the replica index.
    Out: (crc32(kind), crc32(sorted param names), encoded values in name order).
    """
    names = sorted(params)
    return (
        zlib.crc32(kind.encode()),
        zlib.crc32(",".join(names).encode()),
        *(encode_param(params[k]) for k in names),
    )


def job_seed(kind: str, params: dict) -> np.random.SeedSequence:
    """SeedSequence for one job (see module docstring)."""
    return np.random.SeedSequence(MASTER_SEED, spawn_key=job_key(kind, params))


def job_rng(kind: str, params: dict) -> np.random.Generator:
    """Generator (PCG64) for one job."""
    return np.random.default_rng(job_seed(kind, params))
