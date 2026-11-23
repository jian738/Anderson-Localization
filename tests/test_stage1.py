"""Pipeline tests for Stage 1: job definitions, seeding, cache reuse, analysis."""
import numpy as np
import pytest

from anderson import config, jobs, stage1


def test_initial_vector_jobs_share_disorder_stream():
    # Test 2 relies on different starting vectors seeing the SAME disorder.
    a = stage1._fixed_lyap(1.0, 0.5, 1_000, 10, 0, init=0)
    b = stage1._fixed_lyap(1.0, 0.5, 1_000, 10, 0, init=2)
    assert a.seed_inputs() == b.seed_inputs()
    assert a.path("quick") != b.path("quick")


def test_distinct_jobs_get_distinct_files_and_streams():
    js = [j for g in stage1.stage1_jobs("full").values() for j in g]
    by_path = {}
    for j in js:
        by_path.setdefault(j.path("full"), j)
    seeds = {(k, tuple(sorted(sp.items()))) for k, sp in (j.seed_inputs() for j in by_path.values())}
    # Only init-variants may share a stream; all other distinct files differ.
    n_init_shared = sum(1 for j in by_path.values() if j.params.get("init", 0) != 0)
    assert len(seeds) == len(by_path) - n_init_shared


def test_quick_pipeline_runs_caches_and_analyses(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    all_jobs = [j for g in stage1.stage1_jobs("quick").values() for j in g]
    first = jobs.run_jobs(all_jobs, "quick", workers=2, log=lambda *_: None)
    assert first["n_run"] == first["n_total"] > 0
    second = jobs.run_jobs(all_jobs, "quick", workers=2, log=lambda *_: None)
    assert second["n_run"] == 0                       # restart reuses every cached job
    res = stage1.analyze("quick")
    assert (tmp_path / "quick" / "stage1" / "analysis.json").exists()
    # Quick statistics are ~1 %, enough to see the 9.4 % band-centre anomaly.
    assert res["accept"]["T4 E=0 above 96"]["verdict"] == "pass"


def test_reference_xi_switches_at_band_centre():
    assert stage1.reference_xi(1.0, 0.0) == pytest.approx(105.045)
    assert stage1.reference_xi(1.0, 0.5) == pytest.approx(90.0)


def test_extrapolation_rule_adds_w4_only_when_needed():
    W = np.array([0.25, 0.5, 1.0, 2.0])
    se = np.full(4, 1e-3)
    linear = 1 - 0.01 * W**2
    assert stage1._extrapolate(W, linear, se)["used"] == "W2"
    curved = 1 - 0.01 * W**2 + 0.004 * W**4
    out = stage1._extrapolate(W, curved, se)
    assert out["used"] == "W4" and out["W4"]["a"] == pytest.approx(1.0)
