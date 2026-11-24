"""Test-wide setup.

One BLAS thread, as anderson/run.py does for production. Without it the Stage 4 GOE tests
let eigvalsh spread over every core (fast suite took 224 s instead of ~20 s, at 820 % CPU)
and would compete with any production run.

BLAS reads these variables when numpy is first imported, so this only works if numpy is
not imported yet. Third-party pytest plugins in compbio imported it first; they are
disabled in pyproject.toml (addopts). NUMPY_PRELOADED records whether that held.
"""
import os
import sys

NUMPY_PRELOADED = "numpy" in sys.modules

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
