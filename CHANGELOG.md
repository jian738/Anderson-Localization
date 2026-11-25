# Changelog

## v4.1: Stage 4 follow-up, deep localized points (2026-11-25, branch stage-4)

### Results
- W = 60, 80, 100 for all L (39 jobs, 434 s wall). L = 14: 0.3895, 0.3870, 0.3897 (+-0.0014).
  Post-hoc check C2b (W = 100) passes (dev +0.0035); registered C2 (W = 30) stays FAIL.
- Report lines corrected (were false in v4): C4 verdict pass -> FAIL; crossing and fit SEs (bootstrap
  streams changed, bug below); bug 2 row.

### Fixed
- Bootstrap used one stream for all points in key order, so adding points changed other points'
  draws and flipped C4. Now one stream per (L, W).
- C2 used max(W) and would have moved to W = 100; pinned at the registered W = 30.

## v4: Stage 4, level-spacing ratio (2026-11-25, branch stage-4)

Report: `docs/results/stage-4.md`. Criteria: `docs/results/stage-4-acceptance.md` (pre-registered).
Figures: `docs/results/stage-4-figures/` (F8, F9, S5).

### Results
- 592 jobs, L = 6-14, 6782 s wall / 15.1 core-h (projected 6606 s).
- C1 pass: W = 6, L = 14 gives 0.5316 +- 0.0012 (GOE 0.5307).
- C2 FAIL: W = 30, L = 14 gives 0.4104 +- 0.0014 (Poisson 0.3863). Diagnostic: W = 100 reaches
  0.3858-0.3889 for L = 8-12, so W = 30 was too shallow, not a kernel bias.
- C3 marginal: z = +2.0 at W = 14 (needed 3), -8.8 at W = 19.
- C4 FAIL, narrow: 8 resolvable pairs, r_x 0.516-0.521, but pair 10-12 is 2.88 sigma below GOE (needed 3).
- Crossing 6-14: W_x = 16.39 +- 0.19, 1.1 sigma below Stage 3 W_c 16.68.
- Scaling fit not constrained (as predicted by the pre-data validation, fit sd 1.05 / 0.68):
  W_c 16.06 +- 0.89, nu 0.51 at bound, 343/500 refits on a bound. C5 passes with no power; nu not measured.

### Added
- `anderson/levels3d.py`, `anderson/stage4.py`, Stage 4 figures, `stage4` CLI subcommand.
- `scripts/stage4_pilot.py`, `scripts/stage4_c2_diagnostic.py`.
- Tests: kernel known answers (16 fast, 1 slow), pipeline and analysis (13), BLAS-thread regression (2).

### Changed
- Dense grid starts at W = 13 (plan: 14), approved before data.
- `stage3.validate_fitter` takes `truth=` and `truth_model=`; Stage 3 defaults unchanged.

### Fixed
- Tests ignored the one-BLAS-thread setting because pytest plugins imported numpy first.
- Crossings with no root in the local fit were counted as crossings with W_x = NaN.

## v3: Stage 3, crossings, slope and scaling fit (2026-11-23, branch stage-3)

Report: `docs/results/stage-3.md`. Figures: `docs/results/stage-3-figures/` (F5-F7, S4). No new simulation.

### Results
- Slope method: 1/nu = 0.644 +- 0.011 (nu = 1.55 +- 0.03), Q = 0.33. nu = 1 rejected in all 11 variants
  (z = -13 to -43). Moving W* by about 0.3 moves 1/nu by 0.03 (3 sigma): the realistic error is larger.
- Crossings drift: W_x 16.329 +- 0.034 (pair 4-8) to 16.491 +- 0.029 (6-12), difference z = 3.5.
  Median over 36 pairs: W_x = 16.465, Lambda_x = 0.584.
- Scaling fit, pre-registered n_R = 2: chi2 = 263/179, rejected. n_R = 3 (Q = 0.67): W_c = 16.68 +- 0.18,
  nu = 1.58 +- 0.17, y = -1.14 +- 1.03 (unconstrained), Lambda_c = 0.554.
- Stability table: parameters move with the smallest M and with the window; 4 of 9 rows have > 25 % of
  bootstrap refits on a bound. The pre-stated M = 14 trigger (y unconstrained) fires; not run.

### Added
- `anderson/stage3.py` (bootstrap, local-fit crossings, slope method, variable-projection scaling fit,
  model selection, collapse), Stage 3 figures in `plots.py`, `stage3` CLI subcommand (full mode only).
- 11 tests + 1 slow synthetic-validation test (200 sets, bias and bootstrap coverage).

### Changed
- Model rule: smallest n_R with Q >= 0.05 (the plan's n_R = 2 is rejected).
- Bootstrap errors for the fit, since Hessian errors were too small on synthetic data (pull sd 1.2 / 1.7).

### Fixed
- Bootstrap dropped refits on a bound, understating the y error; kept now. Selection test fixture corrected.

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
