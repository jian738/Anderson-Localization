# Changelog

## Unreleased (branch stage-1)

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
