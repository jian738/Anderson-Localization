# Stage 4: level-spacing ratio on periodic cubes (tests docs/analytics.tex, Sec. 6)

## In plain words: do the energy levels "repel"?

**The question.** Does an electron in a disordered crystal spread out (a metal) or get stuck (an
insulator)? Stages 1–3 answered this by watching how fast a wave dies along a long bar. Stage 4 asks
the same question a different way: by looking only at the list of allowed energies.

**The idea.** When electrons spread out, neighbouring energy levels "know about" each other and push
apart. Their spacings are regular, like people in a queue keeping their distance. When electrons are
stuck in separate places, the levels ignore each other. Their spacings are random, like raindrops
landing on a line.

**What we measure.** For every three neighbouring levels we take the smaller gap divided by the
larger one, called r̃. Averaged over many levels:
- r̃ ≈ 0.53 means the levels repel (metal, the "GOE" value).
- r̃ ≈ 0.39 means the levels are independent (insulator, the "Poisson" value).

**How we did it.**
1. **Build a crystal.** Make a cube of L × L × L sites. Give each site a random energy between −W/2
   and +W/2. Let electrons hop between neighbouring sites. The edges wrap around, so there are no
   surfaces to distort the result.
2. **Get all its energies.** Write this as a matrix and compute every eigenvalue exactly. A 14³ cube
   has 2,744 of them.
3. **Use only the middle.** Keep the central 10% of the levels. That is where the transition happens,
   and where the level density is roughly constant.
4. **Repeat.** Average r̃ over hundreds to thousands of random crystals per (L, W) point. Each crystal
   is one independent sample.
5. **Find the crossing.** Plot r̃ against W for each cube size. The point where the curves cross is W_c.
6. **Error bars.** Resample whole crystals (a bootstrap) to get uncertainties. Levels from the same
   crystal are correlated, so treating each level as independent would make the error bars about 16%
   too small.

**How we know the code is right.**
- **Known answers first.** With no disorder the energies have an exact formula, and the code matches
  it to 10⁻¹⁰.
- **Reference cases.** Pure random matrices with known answers give r̃ = 0.5307 (GOE) and 0.3863
  (Poisson), and the code reproduces both within error. We also checked these two cases are far enough
  apart that the test could actually fail.
- **Test the fitter on fake data.** Before touching real data, we fed the fitting routine synthetic
  curves with a known W_c and ν. It recovered W_c but could not pin down ν at these sizes. That warned
  us in advance not to trust ν.
- **Rules written before the data.** The pass/fail criteria (C1–C6) were fixed and committed before
  production ran. Checks added afterwards are labelled "post hoc."
- **Reproducible.** Every random crystal comes from a fixed seed tied to its (L, W). Reruns are
  bit-identical, and adding new points doesn't change old ones (this was a bug we fixed, and a test
  now guards it).
- **Error bars check out.** Batches of the data scatter as much as the error bars predict (χ² = 357
  for 350 expected).

**What we found.**
- The metal limit is correct: r̃ = 0.5316 ± 0.0012 at weak disorder.
- The insulator limit only appears at very strong disorder. At W = 30 we got 0.41, not 0.39, so check
  C2 failed. At W = 100 it reached 0.3897 (post hoc).
- The curves cross at W_c ≈ 16.1 ± 0.9, which agrees with Stage 3's 16.68 but with a wide error. The
  best single pair of sizes (6 and 14) gives 16.39 ± 0.20.
- As the fake-data test predicted, the cubes are too small to pin down ν.

**Why it matters.** Two unrelated methods, wave decay and level statistics, point to the same
transition. In drug-discovery terms, it is like confirming a hit with an orthogonal assay. The
fake-data test plays the role of validating an assay on known actives before you screen.

Pre-registered criteria: `docs/results/stage-4-acceptance.md` (committed 3463897, before any code or data).
Production (option b, approved): L = 6, 8, 10, 12, 14; dense W = 13–19 (step 0.25), coarse W = 6–10 and 22–30;
central 10 % of levels; 300–3500 realisations per dense point (SE 0.0010–0.0012).
592 jobs, 6782 s wall on 8 workers, 15.1 core-h (projected 6606 s, ratio 1.03).
Raw output: `results/full/stage4/analysis.json`; log `results/full/stage4_run.log`.
Figures: `docs/results/stage-4-figures/` (F8, F9, S5).

## 1. Results

**The level ratio shows the transition and crosses near the transfer-matrix W_c, but at L ≤ 14 it does not
measure ν, and it does not reach the Poisson limit by W = 30.**

| # | Criterion | Verdict | Numbers |
|---|---|---|---|
| A1–A4 | Kernel gate | pass | W = 0 spectrum to 1e-10; GOE at n = 2744: 0.5275 ± 0.0028 (−1.1σ); Poisson within 3σ |
| A5 | Shift-invert | n/a | dense diagonalisation used throughout |
| A6 | Error bars | pass | batch-mean χ² = 357/350 (Q = 0.38), pull sd 0.95. Naive per-level SE is 16 % too small (ratio 1.16, L = 8, W = 16.5) |
| C1 | Extended limit | **pass** | W = 6, L = 14: 0.5316 ± 0.0012 (GOE 0.5307, dev +0.0009) |
| C2 | Localized limit | **FAIL** | W = 30, L = 14: 0.4104 ± 0.0014 (Poisson 0.3863, dev +0.024, tolerance 0.01) |
| C2b | Localized limit at W = 100 (follow-up, **post hoc**) | pass | W = 100, L = 14: 0.3897 ± 0.0014 (dev +0.0035, 2.5σ) |
| C3 | Ordering flips | **marginal** | pair 6–14: z = +2.0 at W = 14 (needed ≥ 3), z = −8.8 at W = 19 |
| C4 | Crossing value between limits | **FAIL** (narrow) | 8 resolvable pairs: r_x = 0.5157–0.5214, all > 40σ above Poisson; 7 are ≥ 4.6σ below GOE, but 10–12 is 2.88σ below (needed 3) |
| C5 | W_c vs Stage 3 (16.68 ± 0.18) | pass, **no power** | scaling fit W_c = 16.06 ± 0.89, z = −0.7; that fit is not constrained (below) |
| C6 | ν | not constrained | ν = 0.51 ± 0.36, at the lower bound 0.5; 343 of 500 refits on a bound |

- **Crossings** (local quadratic, 9 points, 2000 bootstrap draws):

  | pair | W_x | r_x |
  |---|---|---|
  | 6–14 | 16.39 ± 0.20 | 0.5165 ± 0.0014 |
  | 6–10 | 16.48 ± 0.26 | 0.5159 ± 0.0014 |
  | 6–8 | 16.54 ± 0.47 | 0.5157 ± 0.0024 |
  | 6–12 | 15.64 ± 0.29 | 0.5200 ± 0.0016 |
  | 8–10 | 16.24 ± 0.50 | 0.5175 ± 0.0029 |
  | 8–14 | 16.01 ± 0.40 | 0.5188 ± 0.0025 |
  | 10–14 | 15.96 ± 0.36 | 0.5192 ± 0.0024 |
  | 10–12 | 15.48 ± 0.54 | 0.5214 ± 0.0032 |
  | 8–12, 12–14 | no resolvable crossing (curves equal within errors over W 13–19) | – |

  - The most precise pair, 6–14, is 1.1σ below the Stage 3 W_c (combined error 0.27).
  - All eight W_x lie at or below 16.68. They share sizes, so they are not independent and I do not average them.
  - No drift with L can be measured: errors grow to 0.4–0.5 for pairs without L = 6.
- **Scaling fit.** Smallest adequate n_R (Q ≥ 0.05) as in Stage 3. Every row except one has more than 25 % of
  refits on a bound (†), so its parameters are not constrained:

  | row | n_R | W_c | ν | refits on bound |
  |---|---|---|---|---|
  | all dense † | 1 | 16.06 ± 0.89 | 0.51 ± 0.36 | 343 |
  | L ≥ 8 † | 2 | 16.83 ± 0.29 | 1.04 ± 0.27 | 243 |
  | W 14–18 † | 1 | 16.34 ± 0.77 | 0.81 ± 0.66 | 271 |
  | no irrelevant term | 1 | 15.80 ± 0.12 | 1.69 ± 0.10 | 0 |
  | 5 % window | – | no adequate converged model | – | – |

  - The one tight row (no irrelevant term) puts W_c 4.1σ below Stage 3. That model family is known to be biased
    when corrections exist (Stage 3 synthetic test: W_c off by 28σ). Q = 0.31 here only means the noise is too
    large to reject it. It is a warning about drift, not a measurement.
  - This matches the pre-data validation (step 5): at this design, fit sd was 1.05 for W_c and 0.68 for ν.
- **C2 diagnostic** (`scripts/stage4_c2_diagnostic.py`, 200 realisations per point, not production): ⟨r̃⟩ does reach
  Poisson at stronger disorder. W = 100: 0.3858 ± 0.0029 (L = 8), 0.3875 ± 0.0022 (L = 10), 0.3889 ± 0.0019 (L = 12).
  At W = 30 it still falls with L (0.443, 0.436, 0.422, 0.416, 0.410 for L = 6–14). So the kernel is not biased:
  W = 30 is not deep enough in the localized phase at these sizes. The pre-registered test point was the problem.
  C2 stays FAIL as registered.
- **C2 follow-up production points** (W = 60, 80, 100, all L, 200 realisations; added after the data, so post hoc).
  At L = 14: 0.3895 ± 0.0014, 0.3870 ± 0.0013, 0.3897 ± 0.0014. The localized limit is reached by W ≈ 60 at L = 14;
  smaller L still sit 0.006-0.016 above Poisson at W = 60. C2b (W = 100) passes; C2 is unchanged.
- **5 % window.** Values agree with the 10 % window within errors at the coarse points (e.g. W = 30, L = 14: 0.4110
  vs 0.4104). Its larger errors leave the scaling fit with no converged adequate model.

**Bottom line for the project.** The level ratio independently shows the transition. ⟨r̃⟩ is GOE-like below
W ≈ 14, the curves fan out above W ≈ 17 in the localized direction, and crossings fall at W ≈ 15.5–16.5 with
r_x ≈ 0.516–0.521. That agrees with the transfer-matrix W_c at about 1σ for the best pair. It does not give an
independent ν: at L ≤ 14 the curves are too close on the extended side (spread ~0.003 at W = 14).

## 2. Walkthrough
1. Criteria pre-registered (`stage-4-acceptance.md`).
2. Kernel `anderson/levels3d.py`: sparse periodic Hamiltonian, dense `eigvalsh`, central window by count,
   r̃ with NaN for exact degeneracies. Tests A1–A4 (fast and slow).
3. Pilot (`scripts/stage4_pilot.py`): cost per realisation and per-realisation sd. Set the design (options a–c).
4. Production grid `anderson/stage4.py`: seeds keyed on (L, W, batch); per-realisation means stored.
5. Pre-data fitter validation on a pilot-based r̃ fixture (`stage4.validate_r_fitter`).
6. Analysis: realisation bootstrap, A6, crossings and scaling fit via Stage 3 functions, C1–C6.
7. Production run, analysis, C2 diagnostic, figures.
8. Follow-up: W = 60, 80, 100 production points (39 jobs, 434 s); C2 pinned at W = 30, C2b added; bug 4 fixed.

## 3. What works well
- The criteria, analysis and figures were all fixed and tested on synthetic data before the data existed.
  The fitter's lack of power was found before seeing any result, so C6 cannot be blamed on the data.
- The error model holds: batch χ² Q = 0.38, pull sd 0.95. The run matched its projection (ratio 1.03).
- The kernel reaches both limits: GOE at W ≤ 10 (C1), Poisson at W = 100 (diagnostic).
- Stage 3's crossing and fit code was reused by import. `validate_fitter` gained `truth=` with Stage 3 defaults
  unchanged (Stage 3 tests pass).

## 4. Bugs
| # | Cell / file | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | `tests/conftest.py`, `pyproject.toml` | pytest plugins (hydra, typeguard, zarr, anyio) imported numpy before the BLAS thread limit | Fast suite 224 s at 820 % CPU; production workers fell to ~50 % for ~5 min | Plugins disabled in addopts; regression test checks numpy is not preloaded |
| 2 | `stage4.crossings` | A pair with a grid sign change but no root in the local fit was marked `crosses=True` with W_x = NaN | C4 failed on two pairs that have no crossing value (8–12, 12–14) | `_resolved()`: such pairs are "no resolvable crossing"; regression test. C4 then passed at 3.00σ, which bug 4 showed was bootstrap luck |
| 4 | `stage4.bootstrap_points` | One random stream for all points in key order: adding W = 60-100 changed every other point's bootstrap draws | Same data, different SEs; C4 flipped pass → FAIL (pair 10-12: 3.00σ → 2.91σ) | One stream per (L, W), like the simulation seeds; regression test (fails on old code). Final: 2.88σ, C4 FAIL |
| 3 | my workflow | A heredoc piped into `conda run` never ran (conda run does not forward stdin) | An edit silently did nothing; caught by an empty `git diff` | Used the Edit tool; no code change |

## 5. Method improvements (not done)
1. **Fix ν, fit W_c.** With ν fixed at the Stage 3 value (1.58), a fit for W_c alone might be constrained. That is a
   prior, so it must be labelled as such. A synthetic check first would show whether it helps.
2. **Localized limit at W = 60–100.** Production points there would make C2 a fair test. Cheap: L ≤ 12 costs minutes.
3. **Larger L.** Option c (L = 16, ~85 core-h) would add lever arm, but the pre-data validation suggests one more
   size will not constrain ν. Not recommended without a synthetic check at L = 16.
4. **Energy-resolved window.** A fixed energy width instead of a fixed fraction would remove the small change in
   window width with W. The 5 % / 10 % agreement suggests the effect is small.

## 6. Suggested order of work
1. Decide how Stage 4 enters the write-up: as a cross-check of W_c (supported at ~1σ) and the limits, not of ν.
2. If a firmer W_c is wanted: improvement 1, synthetic check first (no compute beyond minutes).
3. Optional: improvement 2, to turn C2 into a fair test.

## 7. Changes made
| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan: dense W = 14–19 | Pilot put the 8/12 crossing at or below 15 | Dense W = 13–19 (approved before data) | Low crossings stay inside the window |
| Plan: A5 shift-invert check | Dense `eigvalsh` is 2 s at n = 2744 | Dense only; A5 not applicable | No approximation in the eigenvalues |
| `validate_fitter` hard-coded the Λ truth | Could not validate the r̃ fit | `truth=`, `truth_model=` arguments | One validator for both stages |
| Tests used all cores | Bug 1 | One BLAS thread enforced | Tests no longer slow production runs |
| NaN crossings counted | Bug 2 | Unresolved pairs reported separately | C4 judges only pairs with a value |
| C2 used the highest W | Adding W = 60-100 would have moved the registered test point | C2 pinned at W = 30; W = 100 is a separate post-hoc C2b | The registered criterion cannot drift |
| Shared bootstrap stream | Bug 4 | Per-point streams | Results do not depend on which other points exist |
| `run.py`: stage1–3 | – | `stage4`; `figures` includes F8, F9, S5 | One command regenerates all figures |
