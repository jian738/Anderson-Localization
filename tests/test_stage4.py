"""Stage 4 pipeline tests: grid, seeds, cache reproducibility."""
import numpy as np

from anderson import stage4
from anderson.seeds import job_key


def test_full_grid_matches_approved_design():
    g = stage4.stage4_jobs("full")
    Ls = sorted({k[0] for k in g})
    assert Ls == [6, 8, 10, 12, 14]
    assert stage4.DENSE_W[0] == 13.0 and stage4.DENSE_W[-1] == 19.0 and len(stage4.DENSE_W) == 25
    for L in Ls:
        assert sum(j.params["n_real"] for j in g[(L, 16.5)]) == stage4.N_REAL[L]
        assert sum(j.params["n_real"] for j in g[(L, 26.0)]) == stage4.N_COARSE


def test_batch_seed_independent_of_batch_size():
    # Re-batching must not change the stream of batch 0 (seed keyed on L, W, batch only).
    a = stage4.level_job(12, 16.5, 0, 120)
    b = stage4.level_job(12, 16.5, 0, 60)
    assert job_key(*a.seed_inputs()) == job_key(*b.seed_inputs())
    assert a.filename() != b.filename()


def test_batches_have_distinct_streams():
    keys = {job_key(*j.seed_inputs()) for j in stage4.stage4_jobs("full")[(14, 16.5)]}
    assert len(keys) == 12


def test_job_reproducible(tmp_path, monkeypatch):
    p = dict(L=4, W=16.0, batch=0, n_real=5)
    j = stage4.level_job(**p)
    from anderson.seeds import job_seed
    a = stage4._run_levels(j.params, job_seed(*j.seed_inputs()))
    b = stage4._run_levels(j.params, job_seed(*j.seed_inputs()))
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert a["r10"].shape == (5,) and np.all((a["r10"] > 0) & (a["r10"] < 1))


def test_validate_fitter_uses_given_truth():
    # Stage 3's validator must score pulls against the truth passed in, not its Lambda
    # fixture (otherwise the Stage 4 validation would report pulls about the wrong W_c).
    from anderson.stage3 import validate_fitter
    L, W, se = stage4.dense_layout(se=1e-5)        # near-noiseless: fits hit the truth
    r = validate_fitter(L, W, se, n_sets=3, truth=stage4.R_SYNTH_TRUTH,
                        truth_model=dict(n_R=2, n_I=1), n_R=2, n_I=1,
                        start=dict(wc=16.5, nu=1.57, y=-2.0, b=0.0))
    assert abs(r["wc"]["mean_fit"] - 16.5) < 0.01
    assert abs(r["nu"]["mean_fit"] - 1.57) < 0.01


def _synthetic_samples(rng, n=400, sd=0.024):
    """Per-realisation samples whose means follow R_SYNTH_TRUTH (dense + coarse grid)."""
    from anderson.stage3 import _basis
    t = stage4.R_SYNTH_TRUTH
    out = {}
    for L in (6, 8, 10, 12, 14):
        for W in stage4.DENSE_W:
            mu = (_basis(np.array([L], float), np.array([W]), t["wc"], t["nu"], t["y"], t["b"], 2, 1)
                  @ np.array(t["a"]))[0]
            out[(L, W)] = mu + rng.normal(0, sd, n)
        out[(L, 6.0)] = 0.5307 + rng.normal(0, sd, n)
        out[(L, 30.0)] = 0.3863 + rng.normal(0, sd, n)
    return out


def _true_crossing(a, b):
    from scipy.optimize import brentq
    from anderson.stage3 import _basis
    t = stage4.R_SYNTH_TRUTH
    f = lambda W, L: (_basis(np.array([L], float), np.array([W]), t["wc"], t["nu"], t["y"],
                             t["b"], 2, 1) @ np.array(t["a"]))[0]
    return brentq(lambda W: f(W, b) - f(W, a), 13.0, 19.0)


def test_crossing_recovers_known_answer():
    rng = np.random.default_rng(11)
    keys, ana, draws = stage4.bootstrap_points(_synthetic_samples(rng), 300, seed=(1, 2))
    cr = {(c["L"], c["L2"]): c for c in stage4.crossings(keys, ana, draws)}
    c = cr[(6, 14)]
    assert c["crosses"]
    assert abs(c["W_x"] - _true_crossing(6, 14)) < 3 * c["W_se"], (c["W_x"], c["W_se"])


def test_bootstrap_se_matches_analytic_se():
    rng = np.random.default_rng(12)
    keys, ana, draws = stage4.bootstrap_points({(6, 16.5): rng.normal(0.5, 0.03, 500)}, 2000, seed=(1, 3))
    assert abs(draws[:, 0].std() / ana[0, 1] - 1) < 0.08


def test_acceptance_limits_and_ordering_on_synthetic():
    rng = np.random.default_rng(13)
    keys, ana, draws = stage4.bootstrap_points(_synthetic_samples(rng, n=1500), 200, seed=(1, 4))
    cr = stage4.crossings(keys, ana, draws)
    sc = {"all dense (L 6-14, W 13-19)": dict(chosen=None)}
    acc = stage4.acceptance(keys, ana, cr, sc)
    assert acc["C1 extended limit"]["verdict"] == "pass"
    assert acc["C2 localized limit"]["verdict"] == "pass"
    assert acc["C3 ordering flips"]["verdict"] == "pass"


def test_acceptance_c2_can_fail():
    # A localized limit 0.02 off must fail C2 (tolerance 0.01): the check is not vacuous.
    rng = np.random.default_rng(14)
    s = _synthetic_samples(rng, n=1500)
    s[(14, 30.0)] = s[(14, 30.0)] + 0.02
    keys, ana, draws = stage4.bootstrap_points(s, 100, seed=(1, 5))
    acc = stage4.acceptance(keys, ana, stage4.crossings(keys, ana, draws),
                            {"all dense (L 6-14, W 13-19)": dict(chosen=None)})
    assert acc["C2 localized limit"]["verdict"] == "FAIL"


def test_rough_crossing_none_when_curves_do_not_cross():
    Ws = np.array([1.0, 2.0, 3.0])
    assert np.isnan(stage4._rough_crossing(Ws, np.zeros(3), np.ones(3)))


def test_stage4_figures_render_from_synthetic():
    from anderson import plots
    rng = np.random.default_rng(15)
    keys, ana, draws = stage4.bootstrap_points(_synthetic_samples(rng), 100, seed=(1, 6))
    cr = stage4.crossings(keys, ana, draws)
    res = dict(points=[dict(L=L, W=W, r=float(ana[i, 0]), se=float(ana[i, 1])) for i, (L, W) in enumerate(keys)],
               crossings=[{k: v for k, v in c.items() if not k.endswith("_draws")} for c in cr])
    plots.apply_style()
    for f in (plots.f8_r_vs_W, plots.f9_r_crossings):
        fig = f(res)
        assert len(fig.axes) == 2
        plots.plt.close(fig)


def test_unresolved_crossing_is_not_counted():
    # Regression: a pair whose local fit has no root (W_x = nan) must be crosses=False,
    # so C4 judges only pairs that have a crossing value.
    assert stage4._resolved(16.4) is True
    assert stage4._resolved(float("nan")) is False
    rng = np.random.default_rng(16)
    keys, ana, draws = stage4.bootstrap_points(_synthetic_samples(rng), 100, seed=(1, 7))
    for c in stage4.crossings(keys, ana, draws):
        assert c["crosses"] == bool(np.isfinite(c.get("W_x", np.nan)))


def test_c2_stays_at_registered_w30_when_deeper_points_exist():
    # Adding W = 60-100 must not move the pre-registered C2 point (it used max W).
    rng = np.random.default_rng(17)
    s = _synthetic_samples(rng, n=1500)
    for L in (6, 8, 10, 12, 14):
        s[(L, 100.0)] = 0.3863 + rng.normal(0, 0.024, 1500)
    s[(14, 30.0)] = s[(14, 30.0)] + 0.02          # registered point fails
    keys, ana, draws = stage4.bootstrap_points(s, 100, seed=(1, 8))
    acc = stage4.acceptance(keys, ana, stage4.crossings(keys, ana, draws),
                            {"all dense (L 6-14, W 13-19)": dict(chosen=None)})
    assert acc["C2 localized limit"]["W"] == 30.0
    assert acc["C2 localized limit"]["verdict"] == "FAIL"
    assert acc["C2b localized limit, follow-up (post hoc)"]["verdict"] == "pass"


def test_bootstrap_draws_independent_of_other_points():
    # Regression: adding a grid point must not change another point's bootstrap draws.
    rng = np.random.default_rng(18)
    a = {(6, 16.5): rng.normal(0.5, 0.03, 200)}
    b = dict(a)
    b[(4, 100.0)] = rng.normal(0.39, 0.03, 200)      # sorts BEFORE (6, 16.5): shifts a shared stream
    ka, _, da = stage4.bootstrap_points(a, 50, seed=(1, 9))
    kb, _, db = stage4.bootstrap_points(b, 50, seed=(1, 9))
    assert np.array_equal(da[:, ka.index((6, 16.5))], db[:, kb.index((6, 16.5))])
