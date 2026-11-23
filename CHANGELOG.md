# Changelog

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
