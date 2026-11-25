# Anderson localization and finite-size crossover — numerics

Phys 262 / AP 284 final project. The numerics test the boxed predictions in
`docs/analytics.tex` (1D Thouless / Kappus–Wegner, ln T statistics, 3D finite-size
scaling, level-spacing ratios).

## Status
| Stage | Content | State |
|---|---|---|
| 0 | Scaffold: seeds, cache, block statistics | done |
| 1 | 1D transfer matrix | done (v1): `docs/results/stage-1.md` |
| 2 | 3D bars, Λ_M | done (v2): `docs/results/stage-2.md` |
| 3 | crossings, slope, scaling fit | done (v3): `docs/results/stage-3.md` |
| 4 | Level-spacing ratio on cubes | done (v4): `docs/results/stage-4.md` |

## Environment
Use the `compbio` conda env. Exact versions are in `environment.yml`, and every
cached result records the versions it ran with.

## Run
```bash
python -m anderson.run stage1 --quick   # smoke test, ~2 s
python -m anderson.run stage1           # full, ~45 s on 8 workers
python -m anderson.run stage2 --quick   # smoke test, ~2 s
python -m anderson.run stage2           # full, ~32 min on 8 workers (4.2 core-h)
python -m anderson.run stage3           # no simulation; analyses the Stage 2 cache, ~2 min
python -m anderson.run stage4 --quick   # smoke test, seconds
python -m anderson.run stage4           # full, ~1.9 h on 8 workers (15 core-h), then analysis
python -m anderson.run figures          # regenerate all figures from cache only
```

## Tests
```bash
python -m pytest            # fast tests (default, ~12 s)
python -m pytest -m slow    # production-gating checks for the bar kernel (~80 s)
```

## Layout
```
anderson/   config, seeds, cache, stats, benchmarks (comparison only), + stage modules
tests/      pytest suite
results/    raw cache, gitignored (results/quick/ and results/full/ never mix)
figures/    quick-mode smoke-test figures only (figures/quick/, gitignored)
docs/       analytics.tex, docs/results/stage-N.md reports, final figures F1–F9 and S1–S5
            in docs/results/stage-N-figures/
```

## Reproducibility
- Each job's random stream is `SeedSequence(MASTER_SEED, spawn_key=f(kind, params))`
  (see `anderson/seeds.py`). This keeps a job's stream fixed when grids change.
- Each job writes one `.npz` file containing its parameters, seed key, git commit
  and package versions. Writes are atomic, so a killed run can be restarted.
