"""Tests for shared infrastructure: seeds, cache, statistics, benchmark guard."""
import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as st

from anderson import cache, seeds, stats
from anderson.config import MASTER_SEED, REPO_ROOT

# ---------------------------------------------------------------- seeds

def test_encode_param_is_unique_and_nonnegative():
    codes = [seeds.encode_param(x) for x in (0, -0.001, 0.001, -0.5, 16.25, 16.5, 12)]
    assert len(set(codes)) == len(codes)
    assert all(c >= 0 for c in codes)
    assert seeds.encode_param(16.25) == 32500


def test_encode_param_refuses_unresolvable_values():
    # 1e-4 would collide with 0 at 1e-3 resolution: refuse rather than collide.
    with pytest.raises(ValueError):
        seeds.encode_param(1e-4)
    with pytest.raises(TypeError):
        seeds.encode_param(True)


def test_job_seed_is_deterministic_and_order_independent():
    a = seeds.job_seed("bar", {"M": 8, "W": 16.5, "rep": 0}).generate_state(4)
    b = seeds.job_seed("bar", {"rep": 0, "W": 16.5, "M": 8}).generate_state(4)
    assert np.array_equal(a, b)


def test_job_seed_differs_across_params_and_kinds():
    base = seeds.job_seed("bar", {"M": 8, "W": 16.5, "rep": 0}).generate_state(4)
    for kind, p in [("bar", {"M": 8, "W": 16.5, "rep": 1}),
                    ("bar", {"M": 8, "W": 16.75, "rep": 0}),
                    ("ratio", {"M": 8, "W": 16.5, "rep": 0}),
                    ("bar", {"L": 8, "W": 16.5, "rep": 0})]:
        assert not np.array_equal(base, seeds.job_seed(kind, p).generate_state(4))


def test_spawn_key_is_the_same_mechanism_as_spawn():
    # Justifies using spawn_key directly: spawn() is exactly spawn_key=(i,).
    spawned = np.random.SeedSequence(MASTER_SEED).spawn(6)[5]
    direct = np.random.SeedSequence(MASTER_SEED, spawn_key=(5,))
    assert np.array_equal(spawned.generate_state(4), direct.generate_state(4))

# ---------------------------------------------------------------- cache

def test_cache_roundtrip_with_provenance(tmp_path):
    p = tmp_path / "stage0" / "job.npz"
    params = {"M": 8, "W": np.float64(16.5)}
    cache.save_result(p, {"x": np.arange(5.0)}, params, seed_key=(1, 2, 3))
    arrays, meta = cache.load_matching(p, params)
    assert np.array_equal(arrays["x"], np.arange(5.0))
    assert meta["params"] == {"M": 8, "W": 16.5}
    assert meta["seed_key"] == [1, 2, 3]
    for k in ("git_commit", "numpy", "scipy", "master_seed", "saved_at"):
        assert k in meta
    assert not list(tmp_path.rglob("*.tmp"))  # atomic write leaves no temp file


def test_cache_missing_returns_none(tmp_path):
    assert cache.load_matching(tmp_path / "nope.npz", {}) is None


def test_cache_refuses_mismatched_params(tmp_path):
    p = tmp_path / "job.npz"
    cache.save_result(p, {"x": np.zeros(1)}, {"W": 16.5})
    with pytest.raises(cache.CacheMismatch):
        cache.load_matching(p, {"W": 16.75})

# ---------------------------------------------------------------- stats

def test_mean_se_matches_formula():
    x = np.random.default_rng(0).standard_normal(10_000)
    m, se = stats.mean_se(x)
    assert se == pytest.approx(x.std(ddof=1) / 100)
    assert abs(m) < 4 * se


def _ar1(phi, n, rng):
    """Unit-variance AR(1) series; integrated autocorrelation (1+phi)/(1-phi)."""
    z = rng.standard_normal(n) * np.sqrt(1 - phi**2)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + z[i]
    return x


def test_block_se_is_calibrated_on_correlated_series():
    # Known answer: for AR(1), SE of the mean -> sqrt((1+phi)/(1-phi)/n).
    # This is the error model used for the bar Lyapunov exponents (Stage 2).
    phi, n, spb = 0.9, 200_000, 2_000
    x = _ar1(phi, n, np.random.default_rng(1))
    m, se = stats.block_mean_se(x.reshape(-1, spb).sum(1), spb)
    se_true = np.sqrt((1 + phi) / (1 - phi) / n)
    assert se == pytest.approx(se_true, rel=0.25)       # 100 blocks: SE of SE ~7%
    naive = x.std(ddof=1) / np.sqrt(n)
    assert naive < 0.4 * se                               # why blocks are needed (~4.4x)
    assert abs(m) < 4 * se_true


def test_weighted_mean_and_chi2():
    m, se, chi2, dof = stats.weighted_mean([1.0, 3.0], [1.0, 1.0])
    assert (m, chi2, dof) == (2.0, 2.0, 1)
    assert se == pytest.approx(1 / np.sqrt(2))
    assert stats.chi2_q(3.7, 4) == pytest.approx(st.chi2.sf(3.7, 4))


def test_weighted_linear_fit_known_cases():
    # Exact line: zero chi2, coefficients recovered.
    x = np.array([0.0, 1.0, 2.0, 3.0])
    f = stats.weighted_linear_fit(np.c_[np.ones(4), x], 2 + 3 * x, np.ones(4))
    assert np.allclose(f["coef"], [2, 3]) and f["chi2"] < 1e-20 and f["dof"] == 2
    # Constant model = weighted mean, with the same error and chi2.
    v, s = np.array([1.0, 3.0, 2.5]), np.array([1.0, 2.0, 0.5])
    g = stats.weighted_linear_fit(np.ones((3, 1)), v, s)
    m, se, chi2, dof = stats.weighted_mean(v, s)
    assert g["coef"][0] == pytest.approx(m) and np.sqrt(g["cov"][0, 0]) == pytest.approx(se)
    assert g["chi2"] == pytest.approx(chi2) and g["dof"] == dof

# ---------------------------------------------------------------- git hygiene

def test_reports_tracked_but_raw_cache_ignored():
    # Bug (Nov 23): `results/` in .gitignore also matched docs/results/, silently
    # excluding stage reports and figures from commits. Pattern is now `/results/`.
    import subprocess

    def ignored(path):
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "-q", path])
        return r.returncode == 0

    assert not ignored("docs/results/stage-1.md")
    assert not ignored("docs/results/stage-1-figures/F1_xi_vs_W.png")
    assert ignored("results/full/stage1/anything.npz")

# ---------------------------------------------------------------- guard

ALLOWED_BENCHMARK_IMPORTERS = {"benchmarks.py", "plots.py", "run.py"}


def test_benchmarks_not_imported_by_computational_modules():
    # Rule: benchmarks are for comparison only, never inputs or starting values.
    offenders = []
    for f in sorted((REPO_ROOT / "anderson").glob("*.py")):
        if f.name in ALLOWED_BENCHMARK_IMPORTERS:
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            if any("benchmarks" in n for n in names):
                offenders.append(f.name)
    assert not offenders, f"benchmarks imported by {offenders}"
