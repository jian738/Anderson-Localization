# Changelog

## v2: Stage 2, 3D bars (2026-11-23, branch stage-2)

Report: `docs/results/stage-2.md`. Figures: `docs/results/stage-2-figures/` (F4, S2, S3).

### Results
- Lambda_M(W) for M = 4-12, W = 14-19 (step 0.25), E = 0: 189 points at 0.25-0.31 % each,
  756 jobs, 1897 s wall / 4.21 core-h (projected 1893 s).
- All 36 size pairs cross inside the window (rough crossings W = 16.03-16.74, median 16.48;
  Lambda = 0.557-0.620, median 0.584). Crossings drift with M (pair 4-8: 16.36, 6-12: 16.56).
- Lambda_M increases with M at W = 14 (z = +6.5 to +9.2) and decreases at W = 19 (z = -4.9 to -10.7).
  Brief test 4: same signs at W = 8 and 24, |z| >= 6.5.
- Error model: replica chi2 = 576.9 / 567 (Q = 0.38); pulls sd 1.007; blocking ratios 1.00 +- 0.006.
- No significant odd/even effect (z = -1.8).

### Added
- `anderson/bar3d.py` (kernel: stencil, QR, blocks, bit-exact save/restore), `stage2.py` (grid,
  per-point estimator, acceptance rules), Stage 2 figures in `plots.py`, `stage2` CLI subcommand.
- 30 tests: 19 kernel known-answer tests, 7 pipeline/analysis tests, 4 slow production-gating tests
  (`pytest -m slow`).

### Changed
- QR interval n_qr = 5 (plan expected 10): the plan's 1e-8 rule rejects 10 at M = 12, W = 16.5.
- Default start frame is a fixed Gaussian frame, not the identity (bug below).
- `run.py`: one `run_stage` path for every stage; `figures` regenerates all stages from cache.

### Fixed
- Identity start frame misordered clean-bar exponents at M = 5, 6; regression test compares columns.

### Verified
- Removing one cache file and rerunning regenerates exactly that job, bit-identically.
- 24 M = 12 jobs accidentally recomputed from scratch were bit-identical to the originals.

## v1: Stage 1, 1D transfer matrix (2026-11-23, branch stage-1)

Report: `docs/results/stage-1.md`. Figures: `docs/results/stage-1-figures/` (F1-F3, S1).

### Results
- E = 0: xi W^2 -> 104.93 +- 0.07 (Kappus-Wegner 105.045, -1.6 sigma), 129 sigma above 96.
- E = 0.5, 0.7, 0.9, 1.1: W -> 0 intercept of xi W^2 / 96(1-E^2/4) within 1.6 sigma of 1.
  E = 1.0 is marginal (-2.5 sigma) under the pre-registered model rule and -0.7 sigma with the
  same model as the other energies.
- The ~1% shortfall at W = 1 in the sandbox run is an O(W^2) correction (asymptotic ratio 0.9918),
  not the start-up transient (<= 0.06% at N = 2e4). The sandbox numbers reproduce within 0.6 sigma.
- <ln T> = -2L/xi within 0.3% for L/xi in [0.1, 10]. Var/|<ln T>| = 1.83 at L/xi = 10; the
  increments reach 2 for L >= 3 xi.

### Added
- `anderson/transfer1d.py` (kernels), `stage1.py` (grids, analysis), `jobs.py` (cached
  process-pool runner), `run.py` (CLI), `plots.py` (style + F1-F3, S1).
- 42 tests: known answers (W = 0 bound, single impurity, flux, chunking invariance), pipeline
  (cache reuse, shared disorder for initial vectors), extrapolation rule.

### Fixed
- `.gitignore` `results/` also matched `docs/results/`; anchored to `/results/`, with a test.
- Initial-vector test tolerance ignored chain-to-chain fluctuation of the burn-in growth
  (a test-design error, not a code bug).
- PDF figures embedded a timestamp; now byte-identical across reruns.

### Verified
- A forced rerun at a clean commit (7d49577) reproduces analysis.json exactly.

## v0 scaffold (branch stage-1)

### Added
- Scaffold: `anderson/config.py`, `seeds.py`, `cache.py`, `stats.py`, `benchmarks.py`;
  `tests/test_infra.py` (12 tests); `environment.yml` pinning the `compbio` versions.
- Seeds are keyed by job parameters through `spawn_key`, so adding grid points never
  changes existing jobs' streams. A test shows this is the same mechanism as `spawn()`.
- Result metadata is stored inside each `.npz` instead of a JSON sidecar, so data and
  metadata are written in one atomic step.
- Block-average standard error validated on AR(1) (φ = 0.9, n = 2e5, 100 blocks):
  0.00917 vs exact 0.00975. The naive SE (0.00222) is 4.4× too small.
- Guard test: computational modules may not import `benchmarks.py`.
