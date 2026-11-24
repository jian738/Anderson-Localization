# Stage 4 acceptance criteria (pre-registered 2026-11-24, before any Stage 4 data)

Tests `docs/analytics.tex` Sec. 6 (level-spacing ratio). Agreed with Jian before the kernel was written.
Not to be edited after production data exists; changes go in the Stage 4 report as deviations.

## A. Kernel gate (must pass before production)
| # | Check | Pass if |
|---|---|---|
| A1 | Hamiltonian structure | Symmetric; 6 neighbours per site with periodic wrap; on-site variance W²/12 within 3σ |
| A2 | W = 0 spectrum | Eigenvalues equal −2Σcos(2πn/L) to 1e-10 |
| A3 | GOE reference (same size as the largest cube, same window) | ⟨r̃⟩ within 3σ of 0.5307 |
| A4 | Poisson reference | ⟨r̃⟩ within 3σ of 0.3863 |
| A5 | Shift-invert vs full diagonalisation (only if shift-invert is used) | Same central eigenvalues to 1e-8 |
| A6 | Error bars | Bootstrap over realisations matches the realisation-to-realisation spread; synthetic check shows how much the naive per-level SE understates it |

## B. Design (fixed before production)
- Unit = one disorder realisation; errors from a bootstrap over realisations.
- Boundary conditions periodic. Energy window: central 10 % of levels. The 5 % window is a reported
  sensitivity check, not a selection.
- Per-point error target set from the pilot so the crossing error in W is ≤ 0.2 for the main pairs.
  If unaffordable, stop and report.
- Grid: W = 14–19 step 0.25, plus coarse W = 6–10 and 22–30 for the limits.

## C. Physics predictions
| # | Prediction | Pass if | Fail means |
|---|---|---|---|
| C1 | Extended limit | Lowest W, largest L: ⟨r̃⟩ within 0.01 of 0.531, not moving away with L | Bug or band-edge contamination |
| C2 | Localized limit | Highest W, largest L: ⟨r̃⟩ within 0.01 of 0.386 | As C1 |
| C3 | Size ordering flips | ⟨r̃⟩ rises with L at W = 14, falls at W = 19, \|z\| ≥ 3 for the extreme pairs | No transition visible at these sizes |
| C4 | Crossing value | Strictly between the limits, error bars excluding both | Contradicts the analytics box |
| C5 | W_c consistency | \|W_c(levels) − 16.68\| ≤ 2σ combined (Stage 3 fit 16.68 ± 0.18). Without a scaling fit, the largest-pair crossing is used and drift reported | Bug, boundary effect or uncorrected drift: diagnosed and reported, not tuned away |
| C6 | ν | Reported; within 2σ of 1.58 ± 0.17 is a bonus, not required | Not a failure on its own |

Analysis rule as in Stage 3: smallest n_R with Q ≥ 0.05, stability table, share of refits on a bound.

## D. Engineering
- A pytest for every bug fixed; full suite passes.
- Deleting a cache file and rerunning reproduces that job bit-identically.
- `python -m anderson.run stage4` and `figures` regenerate everything from cache.

## Hard stops
1. After the cost pilot, before production (core-hours and wall time for approval).
2. Any A-check that fails without an obvious fix.
3. Anything that deletes files or touches main or git history.
