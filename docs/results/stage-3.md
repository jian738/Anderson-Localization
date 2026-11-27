# Stage 3: crossings, slope method, corrections-to-scaling fit (tests docs/analytics.tex, Sec. 3)

## In plain words: where exactly is the transition, and how sharp is it?

**The question.** Stage 2 showed the curves cross near W ≈ 16.5. Stage 3 turns that into numbers
with error bars: the critical disorder W_c, and the exponent ν, which says how fast the localization
length blows up near the transition. Simple one-loop theory predicts ν = 1; earlier numerical work
gives about 1.57.

**The idea.** Near the transition every curve Λ_M(W) should be the same function of one combined
variable, (W − W_c)·M^(1/ν). Find the W_c and ν that make all sizes collapse onto one curve. Small
bars add a correction that fades as M grows (the "irrelevant" term, with exponent y < 0), so the
fit includes it.

**How we did it.** No new simulation; everything uses the 189 Stage 2 points.
1. **Crossings.** Fit a smooth local curve to each size and find where pairs of sizes cross.
2. **Slope method.** At the crossing, the slope of Λ_M grows like M^(1/ν). Fitting log-slope against
   log-M gives ν directly.
3. **Full scaling fit.** Fit all points at once with W_c, ν, y and a polynomial for the master curve.
   Use the simplest polynomial that fits adequately (probability Q ≥ 0.05).
4. **Error bars by resampling.** Resample each point's raw blocks and refit, 500–2000 times.
5. **Stability table.** Refit with smaller sizes dropped, odd or even sizes only, and narrower W
   windows, to see whether answers depend on these choices.

**How we know the code is right.**
- **Fake data with a known answer.** Before touching real data, we made 500 synthetic datasets with
  known W_c = 16.5, ν = 1.57, y = −2.5, using the real layout and error bars. The fitter recovered
  16.51, 1.564 and −2.55.
- **Error bars that cover.** On the fake data, the standard curvature-based errors were too small, so
  we switched to resampling, which covers the truth 68–69% of the time, as a 1σ interval should.
- **A test that can say no.** Fitting fake data without the correction term gives a clearly bad fit
  (Q ≈ 10⁻²⁵), so a good Q on the real data means something.
- **One answer from many starts.** 81 different starting guesses all reach the same best fit.

**What we found.**
- ν = 1 is ruled out in all 11 slope-method variants (z = −13 to −43). Slope method: ν = 1.55 ± 0.03.
- Full fit: W_c = 16.68 ± 0.18, ν = 1.58 ± 0.17, both consistent with the benchmark (16.54, 1.57).
- The crossings drift with size (z = 3.5) and the correction term is required, but its exponent y
  is not pinned down at M ≤ 12.
- The simple pre-registered model (n_R = 2) fails; the next one up is used, and that choice is flagged
  as data-driven.
- The answers shift when sizes or windows are dropped, so the real uncertainty is larger than the
  headline error bars.

**Why it matters.** These are the numbers the project's prediction box asks for. The stability table
is the honest part: like checking that a hit list doesn't change when you drop one assay plate.

No new simulation. Every number comes from the 189 cached Stage 2 points
(M = 4-12, W = 14-19, 0.25-0.31 % each) through `python -m anderson.run stage3`
(about 2 min). Raw output: `results/full/stage3/{crossings,slope,scaling,analysis}.json`.
Bootstrap: resampling the 600-step blocks within each point (2000 draws for crossings and
slopes, 500 refits for the scaling model). Seeds are fixed.

## 1. Results

**ν = 1 (one loop) is excluded; ν is near 1.57 but its error is dominated by choices, not statistics.**

- **Slope method.** 1/ν = 0.644 ± 0.011 (ν = 1.55 ± 0.03), χ² = 8.0/7 (Q = 0.33), at W* = 16.46.
  - ν = 1 is rejected in every one of the 11 variants, z = −13 to −43.
  - ν = 1.57 is within 1.6σ in 9 of the 11 variants.
  - The two exceptions are W* = 16.20 (1/ν = 0.677, +3.7σ) and W* = 16.76 (0.609, −2.5σ).
  - Moving W* by about 0.3 moves 1/ν by 0.03, three times the statistical error. A W* error of 0.1 would add about 0.01. Treat ±0.03 on 1/ν as the realistic error, not ±0.011.
- **Crossings drift and do not settle by M = 12.** W_x rises with M and Λ_x falls.

  | pair | W_x | Λ_x |
  |---|---|---|
  | 4–8 | 16.329 ± 0.034 | 0.5972 ± 0.0028 |
  | 5–10 | 16.471 ± 0.031 | 0.5834 ± 0.0028 |
  | 6–12 | 16.491 ± 0.029 | 0.5837 ± 0.0029 |

  - 6–12 minus 4–8: ΔW_x = +0.162 ± 0.046 (z = 3.5). 5–10 minus 4–8: +0.142 ± 0.046 (z = 3.1).
  - Median over all 36 pairs: W_x = 16.465, Λ_x = 0.584 (Stage 2 rough: 16.478).
  - Large-M pairs have large errors (11–12: 16.74 ± 0.18), so the drift is not yet measured at the top.
- **Corrections-to-scaling fit (n_R = 3, one irrelevant term, nonlinear b).**
  χ² = 168/177 (Q = 0.67).

  | | fit | bootstrap sd | 68 % interval |
  |---|---|---|---|
  | W_c | 16.68 | 0.18 | 16.58–16.84 |
  | ν | 1.58 | 0.17 | 1.54–1.67 |
  | y | −1.14 | 1.03 | −2.24 to −0.43 |
  | Λ_c | 0.554 | – | – |

  - Against the benchmark (comparison only): W_c 16.54 is 0.8σ below, ν 1.57 is 0.1σ below.
  - 34 of 500 refits ended on a bound (7 %).
  - Rough Gaussian z for ν vs 1: 3.4. The slope method is the better test of ν = 1.
- **The pre-registered base model fails.** n_R = 2 gives χ² = 263/179 (Q ≈ 1e-4). n_R = 3 is the
  first adequate model (n_R = 4: Q = 0.67 too, no change). That selection used the data and is
  flagged as such.
- **The drift is real in the model sense.** Without the irrelevant term every model fails
  (all data: Q < 1e-3 up to n_R = 4; W 15.5-17.5: Q ≤ 0.001).
- **The fit is not stable.** See the table. Rows with more than 25 % of refits on a bound
  are marked †; their parameters are not constrained.

  | rows (smallest adequate n_R) | W_c | ν | y | refits on bound |
  |---|---|---|---|---|
  | all data (3) | 16.68 ± 0.18 | 1.58 ± 0.17 | −1.14 ± 1.03 | 34 |
  | M ≥ 5 (3) † | 16.97 ± 0.21 | 2.05 ± 0.36 | −0.13 | 243 |
  | M ≥ 6 (3) | 16.66 ± 0.18 | 1.60 ± 0.23 | −2.5 ± 2.1 | 123 |
  | M ≥ 7 (3) † | 16.87 ± 0.48 | 1.30 ± 0.35 | −0.34 | 153 |
  | even M only (3) | 16.68 ± 0.16 | 1.53 ± 0.15 | −0.95 ± 1.2 | 38 |
  | odd M only (3) † | 16.92 ± 0.31 | 2.00 ± 0.51 | −0.36 | 196 |
  | W 15–18 (2) † | 17.30 ± 0.29 | 2.92 ± 0.63 | −0.05 | 292 |
  | W 15.5–17.5 (2) | 16.93 ± 0.25 | 0.84 ± 0.27 | −0.47 ± 0.45 | 121 |
  | no b, all data (3) | 16.74 ± 0.21 | 1.62 ± 0.28 | −0.71 ± 0.52 | 51 |

  (Refits on bound out of 500; the full table with every n_R and the 68 % intervals is in
  `scaling.json`.)

**Pre-stated trigger for M = 14.** The rule was "add M = 14 if W_c or ν move with the smallest
M, or y is unconstrained". y is unconstrained (in every row it is either at a bound or has a 68 % interval at
least 1 unit wide; bound hits in 7-58 % of refits). Whether W_c and ν move by more than 2σ is not settled by
these rows because they share data (the shifts are 1-1.4σ in single-row errors). So the trigger
fires on y alone. I have not run M = 14.

**What would have shown a problem, and whether we saw it.**

| Criterion (plan) | Seen? |
|---|---|
| Bootstrap SE differs from Stage 2 SE by > 5 % | No: worst 4.4 %, 94 % within 3 % (noise-limited) |
| Local crossings move > 1σ with window | Marginal: max 1.3σ over 36 pairs; paired z sd 0.5-0.95, mean −0.45 at most |
| Local crossing differs from rough by > 1σ | Yes for 6 of 36 pairs (up to 3.1σ). Rough interpolation is noisier than its error; no median bias (rough − local median = 0.005) |
| Slope 1/ν moves > 1σ with window | Yes for W* (3σ); windows within 1.6σ |
| Fitter pull biased > 0.3σ on synthetic data | No: \|mean pull\| ≤ 0.24 |
| Q < 0.05 or fit on bound | Yes for the pre-registered n_R = 2 base model |
| Crossings drift and do not converge with the correction term | Drift seen (z = 3.5); convergence not demonstrable at M ≤ 12 |

## 2. Walkthrough
1. **Bootstrap** (`stage3.bootstrap_lambda`): resample blocks per point; check against Stage 2 SE.
2. **Crossings** (`crossings`): weighted local quadratic (9 points) per curve, root of the
   difference, errors from bootstrap, three window variants.
3. **Slope** (`slope_exponent`, `slope_study`): derivative of the same local fit at one common W*,
   log-log weighted line, stability rows.
4. **Fitter validation** (`validate_fitter`, `validate_bootstrap_coverage`): synthetic data with
   known truth on the real layout and SEs.
5. **Scaling fit** (`fit_scaling_best`, `select_and_bootstrap`, `scaling_study`): variable
   projection (the a_ij are solved exactly; W_c, ν, y, b are searched), 27 starts, smallest adequate n_R.
6. **Figures**: F5 crossings, F6 slope, F7 collapse, S4 stability (`docs/results/stage-3-figures/`).

## 3. What works well
- The fitter was validated first. On 500 synthetic sets with truth (16.5, 1.57, −2.5): fitted means
  16.51, 1.564, −2.55; every set converged.
- The same validation showed that Hessian errors are too small: pull sd 1.20 (W_c), 1.02 (ν),
  1.71 (y). Bootstrap errors cover correctly (200 sets: 68 % coverage 0.675, 0.69, 0.69;
  pull sd 0.97, 0.82, 0.97).
- The model without the irrelevant term is rejected on synthetic data with one (W_c biased by 28σ,
  Q ≈ 1e-25), so Q can say no.
- 81 starts (a wider grid than the 27 used in production) all reach one minimum on the real data for n_R = 2 and 3 (χ² 263-264 and 168-171).
- F7: all nine sizes lie on one master curve; residuals have sd consistent with the χ² above.

## 4. Bugs
| # | Where | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | `fit_bootstrap` | Dropped refits that ended on a bound | y error too small: pull sd 1.4 in a 60-set test (up to 21 % of draws dropped) | Keep them at the bound, count them in `n_bound`; 200-set pull sd 0.97 |
| 2 | `tests/test_stage3.py` | Selection test used a truth where n_R = 1 is legitimately adequate (Q = 0.13) | Test failed; I committed it failing (918910d) | Stronger a_02 in the fixture, follow-up commit; the rule was right |
| 3 | `tests/test_stage3.py` | "No size dependence must not converge" test was wrong: the model can mimic size-independence (y → bound, Λ_c wrong) and still has χ² = 165/179 | A fit can be adequate and meaningless | Test replaced by a bound test (truth ν = 6); the degenerate rows are marked † |

## 5. Method improvements (not done)
1. Report y as unconstrained, and fit with y fixed at a grid of values (y = −1, −2, −3) to see how W_c and
   ν respond. That is a sensitivity table, not a prior.
2. Take W* in the slope method from the scaling fit (W_c = 16.68), not the crossings median (16.46):
   the W* sensitivity above says this matters (+0.2 in W* would move 1/ν by about −0.02).
3. A joint fit that shares the Λ_M(W) draws across the slope and scaling analyses already works
   (same bootstrap draws); a combined error on ν from both is possible.
4. Block bootstrap treats points as independent. This holds here (independent jobs).

## 6. Suggested order of work
1. Decide on M = 14 (and 16). **Measured** (`docs/results/stage-3-m14-cost.md`): M = 14 on the full grid costs
   2.9-3.9 core-h (22-30 min on 8 workers); M = 16 about 8.6 core-h. The earlier extrapolation in this
   report (about 3 core-h, M^3.5) happened to be close for M = 14. Per the plan I will not run it without your OK.
   The gain is a lever arm of 14/4, not 12/4, and may not fix y: test that on synthetic data first.
2. Alternative to M = 14: more statistics in W = 16-17.5 only, if the y problem is
   noise, not size range. The single test: does y's interval shrink when the errors halve (synthetic check first)?
3. Stage 4 (level ratios) is independent.

## 7. Changes made
| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan base model n_R = 2 | χ² = 263/179 (Q ≈ 1e-4) | Smallest n_R with Q ≥ 0.05 in every row; n_R = 3 chosen | The headline model is data-selected; the table shows every n_R |
| Stage 2 crossings by grid interpolation | No errors; 6 of 36 differ from local fits by > 2σ | Local weighted quadratics with bootstrap errors | Drift of W_x can now be tested (z = 3.5) |
| Hessian errors for the fit | Pull sd 1.20 / 1.71 on synthetic data | Bootstrap refits | The y error is not understated |
| Single start for the fit | Default start ended on a bound in one case | 27 starts, best non-bound | One minimum found from all starts |
| Dropped bound-hit refits | Error too small for y | Kept and counted | Bug 1 |
| `run.py` had stage1, stage2 | – | `stage3` (no jobs, full mode only), `figures` includes F5-F7, S4 | One command regenerates all figures |

### Reconciliation with `docs/analytics.tex`
Not edited. Proposed:
1. Sec. 3.4 prediction ("crossing converges to W_c when the correction term is included"): at
   M ≤ 12 the drift is seen (z = 3.5) and the irrelevant term is required (models without it fail),
   but y is not constrained, so convergence is not demonstrated. Suggested wording: "…the crossing
   drifts with M, and the correction term is required; y is not constrained by M ≤ 12."
2. The slope-method sentence ("the data should clearly favor 1.57"): the data reject ν = 1 at z ≥ 13,
   and are within 1.6σ of 1.57 in 9 of 11 variants, but the W* sensitivity (±0.03 on 1/ν) is
   as large as the gap between 1.55 and 1.57.
3. The two Stage 2 rewordings (insulating limit, Λ_M ∝ M^(d−2)) are still pending.
