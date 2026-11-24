"""Pipeline and analysis tests for Stage 2 (anderson/stage2.py)."""
import numpy as np
import pytest

from anderson import config, jobs, plots, stage2

# ---------------------------------------------------------------- jobs and seeds

def test_replicas_have_distinct_streams_and_settings_do_not_change_them():
    a = stage2.bar_job(8, 16.5, 0, 0.006, 100)
    b = stage2.bar_job(8, 16.5, 1, 0.006, 100)
    tighter = stage2.bar_job(8, 16.5, 0, 0.002, 100)
    assert a.seed_inputs() != b.seed_inputs()
    # A tighter target (or other numerical settings) reuses the same disorder, so a
    # later run can resume from the saved state instead of starting over.
    assert a.seed_inputs() == tighter.seed_inputs() and a.path("full") != tighter.path("full")


def test_full_grid_matches_plan():
    js = stage2.stage2_jobs("full")
    Ms = sorted({M for M, _ in js})
    Ws = sorted({W for _, W in js})
    assert Ms == list(range(4, 13))
    assert len(Ws) == 21 and Ws[0] == 14.0 and Ws[-1] == 19.0
    assert all(len(v) == 4 for v in js.values())
    assert len({j.path("full") for v in js.values() for j in v}) == 9 * 21 * 4

# ---------------------------------------------------------------- per-point estimator

def _fake_rep(rng, gamma, sd, n):
    blocks = rng.normal(gamma * stage2.BLOCK_STEPS, sd * stage2.BLOCK_STEPS, size=(n, 1))
    return {"block_low": blocks, "gammas": np.array([1.0, gamma]), "converged": np.array(True)}


def test_point_summary_pools_blocks_and_calibrates_pulls():
    rng = np.random.default_rng(0)
    reps = [_fake_rep(rng, 0.2, 0.01, 200) for _ in range(4)]
    s = stage2.point_summary(8, reps)
    allb = np.concatenate([r["block_low"][:, 0] for r in reps])
    assert s["gamma"] == pytest.approx(allb.sum() / (allb.size * stage2.BLOCK_STEPS))
    assert s["Lambda"] == pytest.approx(1 / (8 * s["gamma"]))
    assert s["Lambda_se"] == pytest.approx(s["Lambda"] * s["gamma_se"] / s["gamma"])
    assert s["dof"] == 3 and s["converged"] and s["sorted_positive"]
    # independent blocks: merging changes the SE only by noise
    assert all(abs(v - 1) < 0.25 for v in s["se_ratio"].values())


def test_error_model_detects_underestimated_errors():
    # Known case: replicas differ by more than their block SEs -> chi2 test fails.
    rng = np.random.default_rng(1)
    rows = []
    for i in range(30):
        reps = [_fake_rep(rng, 0.2 + 0.002 * rng.standard_normal(), 0.01, 100) for _ in range(4)]
        rows.append({"W": float(i), **stage2.point_summary(6, reps)})
    assert stage2.error_model(rows)["verdict_chi2"] == "FAIL"
    honest = [{"W": float(i), **stage2.point_summary(6, [_fake_rep(rng, 0.2, 0.01, 100)
                                                          for _ in range(4)])} for i in range(30)]
    assert stage2.error_model(honest)["verdict_chi2"] == "pass"

# ---------------------------------------------------------------- predictions on synthetic data

def _synthetic_rows(Ms, Ws, Wc=16.0, lc=0.6, odd_shift=0.0):
    """Exact one-parameter scaling, linear in W: every pair crosses at (Wc, lc)."""
    rows = []
    for M in Ms:
        for W in Ws:
            lam = lc + 0.05 * (Wc - W) * M ** 0.6 + (odd_shift if M % 2 else 0.0)
            rows.append(dict(M=M, W=W, Lambda=lam, Lambda_se=1e-3))
    return rows


def test_crossings_and_monotonicity_on_exact_scaling():
    Ms, Ws = [4, 5, 6, 7, 8], [14.0, 15.0, 16.5, 17.0, 18.0]
    rows = _synthetic_rows(Ms, Ws)
    cross = stage2.rough_crossings(rows, Ms, Ws)
    assert all(c["crosses"] and c["W_x"] == pytest.approx(16.0) for c in cross)
    assert all(c["Lambda_x"] == pytest.approx(0.6) for c in cross)
    mono = stage2.monotonic_at_edges(rows, Ms, Ws)
    assert [v["verdict"] for v in mono.values()] == ["pass", "pass"]
    # Wrong-sign scaling (Lambda falling with M in the metal) must FAIL.
    flipped = [dict(r, Lambda=2 * 0.6 - r["Lambda"]) for r in rows]
    assert {v["verdict"] for v in stage2.monotonic_at_edges(flipped, Ms, Ws).values()} == {"FAIL"}


def test_odd_even_detects_a_zigzag_only_when_present():
    Ms, Ws = list(range(4, 11)), [14.0, 16.0, 18.0]
    assert abs(stage2.odd_even(_synthetic_rows(Ms, Ws), Ms, Ws)["z_odd_minus_even"]) < 1
    zig = stage2.odd_even(_synthetic_rows(Ms, Ws, odd_shift=0.01), Ms, Ws)
    assert zig["z_odd_minus_even"] > 10

# ---------------------------------------------------------------- pipeline

def test_quick_pipeline_runs_caches_analyses_and_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path / "figures")
    all_jobs = [j for v in stage2.stage2_jobs("quick").values() for j in v]
    first = jobs.run_jobs(all_jobs, "quick", workers=2, log=lambda *_: None)
    assert first["n_run"] == first["n_total"] == 18
    second = jobs.run_jobs(all_jobs, "quick", workers=2, log=lambda *_: None)
    assert second["n_run"] == 0
    res = stage2.analyze("quick")
    for key in ("A1 all jobs converged", "A4 exponents sorted and positive"):
        assert res["accept"][key]["verdict"] == "pass"
    assert all(r["rel_err"] <= 0.03 for r in res["rows"])   # pooled is at least one replica
    plots.stage2_figures(res, "quick")
    assert (tmp_path / "figures" / "quick" / "F4_Lambda_vs_W.png").exists()
