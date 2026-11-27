# Stage 2 — 3D bars, Λ_M(W) (tests docs/analytics.tex, Sec. 3)

## In plain words: does a wave die faster in thin bars or thick ones?

**The question.** In 3D, weak disorder gives a metal and strong disorder an insulator. Somewhere in
between, near W ≈ 16.5, is the transition. Stage 2 measures the raw data needed to find it.

**The idea.** We can't simulate an infinite 3D crystal, so we use long bars with an M × M cross
section and measure how far a wave travels along them (ξ_M). The useful number is Λ_M = ξ_M/M,
the decay length in units of the bar's width.
- In a metal, thicker bars let the wave go relatively further: Λ_M grows with M.
- In an insulator the wave is stuck no matter how thick the bar: Λ_M shrinks with M.
- At the transition Λ_M doesn't depend on M, so the curves for different M cross.

**How we did it.**
1. **Build a bar.** M × M cross section (M = 4 to 12), wrapped around at the sides, random site
   energies between −W/2 and +W/2.
2. **Step along it.** Same transfer-matrix idea as Stage 1, but now each step is a 2M² × 2M² matrix.
   We track M² directions at once and re-orthogonalise them every 5 steps (QR), so the slowest-decaying
   direction doesn't get swamped by faster ones. The slowest decay rate gives ξ_M.
3. **Run until precise.** Each run extends until its error is ≤ 0.6%. Four independent runs per
   point give about 0.3%.
4. **Grid.** 9 sizes × 21 disorders, 756 runs, 4.2 core-hours.

**How we know the code is right.**
- **Exact checks.** A clean bar matches the analytic answer to 10⁻⁸. Bars with uncoupled channels
  equal separate 1D chains to 10⁻¹⁰. All the decay rates sum to zero, as physics requires, to 10⁻¹⁰.
- **Numerical accuracy.** Re-orthogonalising every 2 steps instead of 5 changes ξ by ≤ 8×10⁻¹¹, far
  below the statistical error.
- **Error bars are honest.** The four runs at each point scatter exactly as their error bars predict
  (χ² = 577 for 567 expected). Grouping data into longer blocks doesn't change the errors, so
  neighbouring steps aren't secretly correlated.
- **Restartable and reproducible.** A run split in two through save/load is bit-identical to one
  continuous run.
- **Rules written before the data.** All checks were in code before production.

**What we found.**
- All 36 pairs of sizes cross between W = 14 and 19. Rough crossing near W ≈ 16.5, Λ ≈ 0.58, as
  predicted.
- Below the crossing Λ_M grows with M, above it Λ_M falls, in every step at |z| ≥ 4.9.
- The crossing drifts with size (16.36 for sizes 4–8 to 16.56 for 6–12). That drift is expected
  from finite-size corrections, and Stage 3 handles it.
- No significant odd/even M effect (z = −1.8).

**Why it matters.** This is the main dataset. Stage 3 extracts the critical disorder and exponent
from these 189 points, so their precision and honest error bars set the limits of everything after.

Run: `python -m anderson.run stage2` with commit `b2f5062` (clean), 756 jobs
(9 sizes × 21 disorders × 4 replicas). It took **1897 s wall and 4.21 core-h on 8 workers
(projected: 1893 s)**. Quick mode takes 2 s. All numbers below come from
`results/full/stage2/analysis.json`, which is regenerated from the cached job files.

## 1. Results

**Both Stage-2 bullets of the prediction box hold.** At every one of the 189 (M, W) points the
precision is 0.25–0.31% (median 0.30%), and the error bars pass every check.

**The curves cross inside the window.** All 36 size pairs (M, M′) change order between W = 14 and
W = 19, each by more than 2σ at both edges (P2: 36/36).
- Rough crossing points, by linear interpolation between grid points (no error bars; Stage 3 does
  this properly):
  - W_x = 16.03–16.74 (median 16.48);
  - Λ_x = 0.557–0.620 (median 0.584).
- The crossings drift with size. Small pairs cross at lower W and higher Λ:

  | pair | W_x | Λ_x |
  |---|---|---|
  | 4–8 | 16.36 | 0.596 |
  | 5–10 | 16.47 | 0.584 |
  | 6–12 | 16.56 | 0.576 |

  This is the drift the doc attributes to the irrelevant variable (Sec. 3.4). Whether it converges is
  a Stage 3 question.
- At W = 16.5, Λ_M = 0.5872 (M = 4), then 0.5795–0.5834 for M = 5–12. After M = 4 it is flat within
  ±0.002 (about 1σ per point).

**Λ_M grows with M below the crossing and falls above it (P1).** These are consecutive sizes M → M+1:
- At W = 14, every one of the 8 steps is positive, z = +6.5 to +9.2. Λ goes 0.780 → 1.033 for M = 4 → 12.
- At W = 19, every step is negative, z = −4.9 to −10.7. Λ goes 0.469 → 0.370.

**Brief test 4 (outside the window, 2% precision, M = 4, 6, 8, 10).**
- W = 8: Λ = 2.23, 2.99, 3.81, 4.58.
- W = 24: Λ = 0.331, 0.283, 0.249, 0.222.
- Every step has the predicted sign at |z| ≥ 6.5.

**The error bars are honest.**
- The 4 replicas at each point scatter as their block errors predict. Summed over all 189 points,
  χ² = 576.9 for 567 dof (Q = 0.38). The 756 leave-one-out pulls have sd 1.007 and mean 0.004.
- Merging 2, 4 or 8 blocks (600 → 4800 steps) leaves the SE unchanged: ratios 1.001, 0.996 and
  0.993, each ± 0.002–0.006. So 600-step blocks are longer than the correlation time.
- A separate fixed-length check (16 replicas at M = 6, W = 16.5) gives χ² = 13.1 for 15 dof
  (Q = 0.59).

**Odd versus even M: no significant effect.** The zig-zag statistic (mean second difference in M,
odd minus even) is z = −1.8. No threshold was fixed in advance. At −1.8σ I do not call it an effect,
but Stage 3 should check whether dropping odd M changes the fit.

**Numerics are not a source of error.**
- With the QR interval used (n_qr = 5), γ₁ agrees with n_qr = 2 to ≤ 8×10⁻¹¹ (relative) at M = 8 and
  12, W = 8, 16.5 and 24.
- Exponents came out sorted and positive in all 756 runs (A4).
- Every job reached its target (A1). None hit its step cap.

### What would count as disagreement (from the doc's box), and whether we saw it
| Criterion | Seen? |
|---|---|
| No crossing in the window | **No.** All 36 pairs cross between W = 14 and 19 |
| Λ_M not increasing with M for W < W_c, or not decreasing for W > W_c | **No.** All 8 steps have the predicted sign at both edges, \|z\| ≥ 4.9 |
| Crossing far from W ≈ 16.5 or Λ_c far from 0.58 | **No**, at the rough level: median 16.48 and 0.584. The formal test with errors is Stage 3 |
| Crossings drift with M and don't converge once corrections are included | Drift **is seen** (16.36 → 16.56 from pair 4–8 to 6–12). Convergence is tested in Stage 3 |
| Exponent far from the benchmark with an honest small error | Stage 3 |

### Key text output (acceptance printout)
```
[full] 756/756 jobs to run; projected 1893 s wall (15145 core-s on 8 workers)
[full] actual 1897 s wall, 15167 core-s
pass     A1 all jobs converged: {'n_points': 189}
pass     A2 replica chi2 (error model): {'chi2': 576.86047, 'dof': 567, 'Q': 0.37794}
pass     A3 blocking plateau: {'ratio_merge4': 0.99599}
pass     A4 exponents sorted and positive: {}
pass     P1 monotonic in M at W=14.0: {'z': [8.98, 9.05, 9.24, 8.5, 6.54, 8.91, 8.07, 6.79], 'predicted': 'increasing'}
pass     P1 monotonic in M at W=19.0: {'z': [-10.67, -8.55, -7.08, -7.42, -6.63, -4.88, -6.63, -5.11], 'predicted': 'decreasing'}
pass     P2 every pair crosses in window: {'n_cross': 36, 'n_pairs': 36}
```
Slow tests (`python -m pytest -m slow`): 4 passed in 79 s. Fast tests: 68 passed in 12 s.

### Figures
- ![F4](stage-2-figures/F4_Lambda_vs_W.png)
  **F4.** Λ_M = ξ_M/M against W at E = 0, for M = 4–12. Even sizes are in (a) and odd sizes in (b);
  darker blue means larger M. The error bars (0.3%) are smaller than the markers. Dotted lines mark
  the Slevin–Ohtsuki 1999 values (W_c = 16.54, Λ_c = 0.576), drawn for comparison only; nothing in the
  computation uses them.
- ![S2](stage-2-figures/S2_error_model.png)
  **S2.** The error model. (a) Each replica's γ₁ minus the mean of the other three, divided by their
  combined block error, for all 756 replicas, against N(0, 1). (b) SE after merging m consecutive
  600-step blocks, relative to m = 1, for M = 4, 8 and 12 (mean over the 21 W values ± its SE). The
  flat line at 1 shows that the blocks are longer than the correlation time.
- ![S3](stage-2-figures/S3_Lambda_vs_M.png)
  **S3.** Λ_M against M at W = 14 (metal side), 16.5 and 19 (insulator side). The error bars are
  smaller than the markers. At 16.5 the curve is flat from M = 5 on.

## 2. Walkthrough
1. **Kernel** (`anderson/bar3d.py`):
   - A frame of k = M² orthonormal vectors in the 2M²-dimensional space (ψₙ, ψₙ₋₁) is propagated
     with Eq. bar. H_⊥ is applied as an `np.roll` stencil, periodic in both transverse directions.
   - Every n_qr = 5 steps the frame is re-orthonormalised by QR (scipy, economic mode), and log|R_ii|
     is added to the current block.
   - γ_i is the summed log|R_ii| divided by the number of propagation steps.
   - The last column is the doc's γ₁, the smallest positive exponent: ξ_M = 1/γ₁ and Λ_M = ξ_M/M.
2. **Start frame.** A fixed Gaussian frame, the same for every job and seeded separately from the
   disorder. The first 2400 steps (4 blocks) are discarded while the frame converges.
3. **Stopping.** Each replica runs at least 100 blocks of 600 steps. It then extends one block at a
   time until its own block SE is ≤ 0.6% of γ₁. Four independent replicas give ≈ 0.3% per point.
   The cap is 3× the predicted length; no job reached it.
4. **Restart.** Each job file stores the frame, the PCG64 state and the block sums.
   - A run split in two through a save/load is bit-identical to one continuous run (test).
   - Removing one production file and rerunning regenerated exactly that job, bit-identically, in 2 s.
     `analysis.json` was unchanged.
   - Separately, an accidental rerun (see §4, bug 3) recomputed 24 of the M = 12 jobs from scratch;
     all 24 were bit-identical to the originals.
5. **Analysis** (`anderson/stage2.py`):
   - Blocks of the 4 replicas are pooled (equal lengths, independent).
   - Replica χ², leave-one-out pulls and blocking ratios check the error bars.
   - P1 and P2 test the prediction box.
   - All rules were in code before the production run (commit b2f5062).

## 3. What works well
- **Projection matched the run to 0.2%** (1893 s projected, 1897 s actual). The projection came from a
  pilot with 8 concurrent workers. Single-process timings at n_qr = 5 (≈ 17, 56 and 263 µs per step at
  M = 4, 8, 12) are 18–35% below the 8-worker values (23, 72 and 310 µs).
- **The variance factor is stable.** In rel_se² = c·ξ/N, production gives c = 0.925 on average (range
  0.73–1.06, the same at every M). Future costs can be predicted from it.
- **The error model is validated three ways:** replica χ², the blocking plateau, and the fixed-length
  16-replica test. The quoted 0.3% can be trusted as a 1σ statistical error.
- **Every known-answer test is exact, not statistical:**
  - clean bar to 10⁻⁸;
  - decoupled channels equal to 16 separate 1D chains to 10⁻¹⁰;
  - the exponents of the full frame sum to zero, |Σγ| < 10⁻¹⁰.

## 4. Bugs
| # | Cell | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | `bar3d.init_bar`, start frame | The identity frame's leading columns are sites on one row. For the symmetric clean bar their span has exactly zero overlap with some leading transverse modes, so QR can't order them. | Clean bar at M = 5, 6: exact exponent values in the wrong columns. A symmetric system could give a wrong γ₁. Production was unaffected (fixed before it). | Fixed generic Gaussian frame (`generic_frame`). The clean-bar test now compares column by column, so the order is tested. The identity is kept only for the decoupled-channel test, which needs it. |
| 2 | `tests/test_bar3d.py`, sorted-exponent test | Compared two estimators of γ₁ with `==`: summed logs / N versus the mean of block rates. They differ by rounding. | The test failed in the last bit. The code was not wrong. | Compare to 10⁻¹² relative. |
| 3 | Restart check (my shell command, not repo code) | The filename pattern matched nothing, and `mv "results/full/stage2/$f"` with an empty `$f` moved the **whole cache directory** to the scratchpad. The rerun then started recomputing all 756 jobs. | Stopped after 24 jobs (about 5 min). Nothing was lost: the originals were restored, `analysis.json` was identical before and after, and the 24 recomputed jobs were bit-identical. | The path now comes from `Job.path()`, with a `test -f` guard. No test is possible for a shell slip; noted here so it is visible. |
| 4 | `plots.py` F4, S2, S3 | Labels showed literal underscores (Λ_M, W_c). The benchmark label covered the data, then the legend. The S2b y-range clipped points. | Hard to read. | mathtext labels, label moved to an empty region, automatic y-range. |

## 5. Method improvements
1. **Larger M before more precision.**
   - The crossing drift (16.36 → 16.56) suggests the fit will be limited by the size range.
   - Costs were first extrapolated from M^3.2 (M = 14: 2.6 core-h; M = 16: 4.6 core-h). **Corrected
     after a measured pilot (Nov 24): M = 14 is 2.9-3.9 core-h (22-30 min wall); M = 16 is about
     8.6 core-h, because the time per step is not a power law past M = 12.** See
     `docs/results/stage-3-m14-cost.md`.
   - Slevin and Ohtsuki used M up to 14.
2. **0.1% precision would cost about 34 more core-h (≈ 4.2 h wall).** The 0.3% runs could be
   resumed, since their saved states are bit-exact. That needs a small `resume_from` hook in
   `bar_job`, which isn't written yet. Worth it only if Stage 3 shows statistics, not the size
   range, dominate the error.
3. **Optional stopping.** Stopping when the estimated SE reaches the target biases γ₁ by about
   (rel. error)² ≈ 4×10⁻⁵ and the SE slightly low. The pull sd of 1.007 shows this is negligible here;
   at 0.1% it would be smaller still.

## 6. Suggested order of work
1. Stage 3 on these data:
   - crossings with Monte Carlo errors;
   - slope method (ν = 1 vs 1.57);
   - the general corrections-to-scaling fit and its stability table, including the variant
     without odd M.
2. Decide on M = 14 (and maybe 16) only if the stability table shows that W_c or ν moves with the
   smallest M used, or that y is unconstrained.
3. Stage 4 (level ratios) is independent and can run at any time.

## 7. Changes made
| Before | Problem | Now | Why it matters |
|---|---|---|---|
| n_qr = 10 expected (plan) | By the plan's own rule (largest n_qr ≤ 15 matching n_qr = 5 to 10⁻⁸), 10 fails: 1.1×10⁻⁷ at M = 12, W = 16.5 | n_qr = 5. It matches n_qr = 2 to ≤ 8×10⁻¹¹. A slow test enforces the rule | Numerical error (≤ 8×10⁻¹¹) is about 4×10⁷ times below the statistical error, and the threshold was not moved. Cost about +50% time |
| Identity start frame | Bug 1 | Generic fixed frame | γ₁ cannot depend on symmetry accidents |
| Replicas extend together until the combined error reaches target (plan) | Needs coordination between processes | Each replica stops independently at 0.6%; 4 replicas give 0.25–0.31% | Jobs stay independent and restartable |
| Cost model from single-process profiling (232 µs/step at M = 12, plan) | Under 8 concurrent workers the time per step is higher (310 µs at n_qr = 5) | Pilot with 8 workers, measured c | Projection matched the run to 0.2% |
| `run.py` had one function per stage | Duplicated logic | `run_stage(module, jobs, …)`; `figures` regenerates every stage from cache | One code path for every stage |
| README listed `pytest -m slow` with no slow tests | Misleading | 4 slow tests now exist (79 s) | The README command does what it says |

### Reconciliation with `docs/analytics.tex`
1. **Exponent labelling.** The doc numbers the positive exponents upward, with γ₁ the smallest. QR
   returns them in descending order. γ₁ is the last of the M² tracked columns. This is confirmed by
   the full-frame symplectic test, where the M² positive exponents pair with the M² negative ones.
2. **Metallic limit, "Λ_M ∝ M^(d−2)".** At W = 8, Λ grows about linearly (2.23 → 4.58 for M = 4 → 10),
   but Λ/M is not yet constant (0.56 → 0.46). The data are consistent with linear growth plus an
   offset. This is not a precision test.
3. **Insulating limit, "Λ_M → ξ_∞/M".** At M ≤ 12 this regime is not reached, even at W = 24:
   ξ_M = Λ·M still grows with M (1.32 → 2.22 at W = 24; 1.87 → 4.44 at W = 19). Λ decreases with M as
   predicted, but more slowly than 1/M. Suggested wording: "…decreasing with M, and approaching ξ_∞/M
   once M ≫ ξ_∞."
4. **"Cross near W_c ≈ 16.5 at Λ_c ≈ 0.58".** Consistent at the rough level (median crossing 16.48,
   0.584). The comparison with errors is Stage 3.
