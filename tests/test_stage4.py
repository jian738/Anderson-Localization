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
