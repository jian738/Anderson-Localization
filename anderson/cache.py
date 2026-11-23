"""One .npz file per job, carrying its own parameters, seed key and provenance.

Metadata is stored inside the .npz as a JSON string (key '__meta__'), so data and
metadata are written in one atomic step and cannot drift apart.
"""
import datetime
import functools
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy

from .config import MASTER_SEED, REPO_ROOT

META_KEY = "__meta__"


class CacheMismatch(RuntimeError):
    """A cache file exists but was written for different parameters or seed."""


def _to_builtin(x):
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON-serialisable: {type(x).__name__}")


def _normalise(obj) -> object:
    """Round-trip through JSON so comparisons see exactly what is stored."""
    return json.loads(json.dumps(obj, default=_to_builtin))


@functools.lru_cache(maxsize=1)
def _git_info() -> dict:
    """Commit hash and dirty flag of the repo (cached: constant within a run)."""
    def git(*args):
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                           capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit or "unknown",
            "git_dirty": None if status is None else bool(status)}


def provenance() -> dict:
    """Versions, git state, timestamp and platform for a result's metadata."""
    return {
        **_git_info(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "master_seed": MASTER_SEED,
        "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def save_result(path: Path, arrays: dict, params: dict, seed_key=None,
                extra_meta: dict | None = None) -> Path:
    """Write arrays + metadata atomically.

    In:  path (…/name.npz), arrays {name: ndarray}, params (job parameters),
         seed_key (spawn key tuple), extra_meta (anything else worth recording).
    Out: path. Writes to a temp file then os.replace, so a killed run never leaves
         a half-written file that a restart would trust.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"params": params, "seed_key": list(seed_key) if seed_key else None,
            **provenance(), **(extra_meta or {})}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays, **{META_KEY: np.array(json.dumps(meta, default=_to_builtin))})
    os.replace(tmp, path)
    return path


def load_result(path: Path):
    """Read a result file.

    In:  path.
    Out: (arrays dict, meta dict), or None if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z[META_KEY]))
        arrays = {k: z[k] for k in z.files if k != META_KEY}
    return arrays, meta


def load_matching(path: Path, params: dict):
    """Load a cached result only if it was made for these params and master seed.

    Out: (arrays, meta) or None if absent. Raises CacheMismatch rather than silently
         reusing or overwriting a file computed for something else.
    """
    loaded = load_result(path)
    if loaded is None:
        return None
    arrays, meta = loaded
    if meta.get("master_seed") != MASTER_SEED:
        raise CacheMismatch(f"{path}: written under a different MASTER_SEED")
    if meta.get("params") != _normalise(params):
        raise CacheMismatch(f"{path}: params {meta.get('params')} != {_normalise(params)}")
    return arrays, meta
