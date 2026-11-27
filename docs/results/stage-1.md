# Stage 1 — 1D transfer matrix (tests docs/analytics.tex, Sec. 2)

## In plain words: how far does a wave get along a disordered wire?

**The question.** In a perfect one-dimensional wire an electron wave travels forever. Add random
bumps and the wave dies off exponentially. The distance over which it dies is the localization
length ξ. Theory predicts ξ exactly for weak disorder: ξ ≈ 96(1 − E²/4)/W² at most energies, and a
special value 105.05/W² at the band centre (E = 0). Stage 1 checks these formulas, and checks that
the code is good enough to trust for the 3D stages.

**The idea.** Instead of solving the whole wire at once, we step along it site by site. Each step
is a small 2 × 2 matrix (the "transfer matrix"). Multiply many of them and the wave's size grows or
shrinks at a steady rate. That rate is 1/ξ.

**How we did it.**
1. **Build a wire.** Give each site a random energy between −W/2 and +W/2.
2. **Step along it.** Multiply transfer matrices for up to 10⁵ sites, rescaling the vector every
   step so the numbers never overflow. Record its growth at checkpoints.
3. **Throw away the start.** The first 10ξ sites are discarded, because the wave needs time to
   forget its arbitrary starting value.
4. **Repeat.** Average over many independent wires, sized so each point is 0.06–0.1% precise.
5. **Extrapolate.** Plot ξW² against W² and extend the line to W = 0, where the theory is exact.
6. **Finite wires.** Separately, put a disordered segment between clean leads and measure how much
   of the wave gets through (transmission T), for lengths from 0.1ξ to 10ξ.

**How we know the code is right.**
- **Exact checks.** A single impurity gives the textbook transmission formula, and probability is
  conserved (what is transmitted plus what is reflected equals 1).
- **Starting point doesn't matter.** Four different starting vectors give the same ξ within 0.64
  standard errors, and identical values (to 10⁻¹⁶) after a long burn-in.
- **A test that could fail.** The band-centre value must land near 105, not the generic 96. It came
  out 129σ above 96, so the code sees the special E = 0 effect.
- **Rules written before the data.** The fit models and pass/fail thresholds were fixed in code
  before the production run.
- **Reproduces earlier work.** An independent rerun of your earlier sandbox numbers agrees within 0.6σ.

**What we found.**
- Band centre: ξW² → 104.93 ± 0.07, against the predicted 105.045 (−1.6σ). Pass.
- Generic energies: 4 of 5 pass. E = 1.0 is "marginal" (−2.5σ) under the pre-registered model
  choice, and −0.7σ with the same model as the other energies. The second number is post hoc.
- The ~1% shortfall seen earlier is a real O(W²) correction, not a start-up artefact.
- ⟨ln T⟩ = −2L/ξ holds at every length. The claim Var(ln T) = 2|⟨ln T⟩| only holds for the
  increments and only for long wires (L ≳ 3ξ).

**Why it matters.** 1D is the one case with an exact answer. Matching it is the known-actives check
for the code before it is used in 3D, where no exact answer exists.

Run: `python -m anderson.run stage1` with commit `7883795`, 224 jobs.
It took 44 s wall and 349 core-s on 8 workers (projected: 43 s). Quick mode takes 1.5 s.
All numbers below come from `results/full/stage1/analysis.json`, which is regenerated from the
cached job files.

## 1. Results

**Band centre (E = 0).** ξW² → **104.93 ± 0.07**, against Kappus–Wegner 105.045 (−1.6σ). The fit is
the pre-registered a + bW², with Q = 0.43. That is **129σ above 96**, so the k = π/2 resonance is
sampled correctly. Post hoc, a + bW² + cW⁴ gives 105.01 ± 0.09.

**Generic energies.** ξW²/[96(1 − E²/4)] extrapolated to W → 0. Each row uses the model the
pre-registered rule picked (add W⁴ only if the W² fit has Q < 0.01):

| E | model | intercept a | z = (a−1)/σ | verdict | post hoc, W²+W⁴ at every E |
|---|---|---|---|---|---|
| 0.5 | W⁴ | 1.0005 ± 0.0009 | +0.6 | pass | same |
| 0.7 | W⁴ | 1.0015 ± 0.0009 | +1.6 | pass | same |
| 0.9 | W⁴ | 1.0013 ± 0.0009 | +1.4 | pass | same |
| **1.0** | **W²** | **0.9984 ± 0.0006** | **−2.5** | **marginal** | 0.9994 ± 0.0009 (−0.7σ) |
| 1.1 | W⁴ | 1.0007 ± 0.0009 | +0.8 | pass | same |

**The ~1% shortfall in your Appendix A is an O(W²) correction, not the start-up transient.**
- The appendix run reproduces: ξ = 104.25 ± 0.12, 89.16 ± 0.09 and 70.83 ± 0.07 at E = 0, 0.5, 1.0, against
  104.2, 89.1 and 70.9 (z = +0.3, +0.4, −0.6).
- The transient constant C (an offset in ln‖v‖ from the starting vector) is small. At W = 1 it is
  0.007 ± 0.033, 0.070 ± 0.031 and 0.167 ± 0.034 for E = 0, 0.5, 1.0. At N = 2×10⁴ that moves ξ by at
  most **0.06%**.
- Long burned runs (N = 10⁵, 10⁴ chains) still give **0.9918 ± 0.0003** (E = 0 and 0.5) and
  **0.9845 ± 0.0003** (E = 1.0) at W = 1.
- The deficit grows roughly like W²: 0.3%, 0.8% and 2.5% at W = 0.5, 1 and 2 (E = 0).

**ξ(E) at W = 1:**
- It is symmetric in E (χ² = 67.9 for 58 ±E pairs, Q = 0.18).
- The band-centre peak is ξ(0) = 104.10 ± 0.11, 8.4% above the parabola. Half of the excess is gone
  by |E| ≈ 0.12, and at E = 0.25 it is 0.7%.
- No anomaly is visible at E = 1 at the 0.1% level: E = 0.90–1.10 in steps of 0.01 all lie in
  0.983–0.987.

**Breakdown of perturbation theory.** The ratio leaves 1 by more than 5% in these places:
- At W = 4 for E = 0.9–1.1 (ξ ≈ 4.6–5.1) and at W = 6 for E = 0.5–0.7 (ξ ≈ 2.8).
- At the band edge for W = 1, already at |E| = 1.8, where ξ = 19.7. There ⟨η²⟩ = W²/(48 sin²k) = 0.11,
  so the condition that fails is ⟨η²⟩ ≪ 1, not ξ ≫ 1.
- At E = 2, ξ = 7.95, while the parabola gives 0.

**Finite length.** These use clean leads with T = 1/|M₂₂|²; ξ is measured.
- ⟨ln T⟩ = −2L/ξ holds within 0.3% for every L/ξ from 0.1 to 10 at W = 0.5, 1 and 2. The worst point is
  0.990 ± 0.003, at W = 2 with L = 2 sites.
- Var(ln T)/|⟨ln T⟩| is **not** 2 at finite L. At W = 0.5 it is 0.17, 0.44, 0.96, 1.50 and **1.83 ± 0.01**
  at L/ξ = 0.1, 0.3, 1, 3 and 10. The offset Var − 2|⟨ln T⟩| is about −3 (−3.4, −3.6, −2.8 at W = 0.5, 1, 2).
- The variance **increments** do follow single-parameter scaling: ΔVar/Δ|⟨ln T⟩| = 1.94–2.02 for
  L/ξ ≥ 3, at all three W.

**Initial vector.** Without burn-in, the chain-mean ξ differs between 4 starting vectors by at most
0.64 standard errors (SE). With a 10ξ burn-in the difference is 0.004 SE. Per chain, after a 50ξ
burn-in, the largest difference is 8.7e-17 (unit test).

### What would count as disagreement (from the doc's box), and whether we saw it
| Criterion | Seen? |
|---|---|
| Coefficient ≠ 96(1−E²/4) (E ≠ 0) beyond the extrapolation error | **No.** 4 of 5 energies pass. E = 1.0 is −2.5σ under the pre-registered rule and −0.7σ with the same model as the other energies (see §4) |
| Coefficient ≠ 105.05 at E = 0 beyond the extrapolation error | **No** (−1.6σ) |
| ξ depends on starting vector or chain length beyond O(1/√N) | **No.** Starting vector: ≤ 0.64 SE. Chain length: transient ≤ 0.06% at N = 2×10⁴ |
| Failure-mode check: E = 0 coefficient near 96 | **No** (129σ above 96) |
| ⟨ln T⟩ = −2L/ξ | **Holds** at every L/ξ tested |
| Var(ln T) = 2\|⟨ln T⟩\| | **Holds only for L ≫ ξ, and only in increments.** At L/ξ = 10 the ratio is still 1.83. This is a wording issue in the box (see §7), not a physics disagreement |

### Key text output (acceptance printout)
```
pass     T3/4 E=0.0   a=0.99892 ± 0.00066  z=-1.64  model=W2  Q=0.43
pass     T3/4 E=0.5   a=1.00050 ± 0.00090  z=+0.56  model=W4  Q=0.32
pass     T3/4 E=0.7   a=1.00146 ± 0.00089  z=+1.63  model=W4  Q=0.14
pass     T3/4 E=0.9   a=1.00126 ± 0.00089  z=+1.41  model=W4  Q=0.62
marginal T3/4 E=1.0   a=0.99838 ± 0.00064  z=-2.52  model=W2  Q=0.16
pass     T3/4 E=1.1   a=1.00066 ± 0.00088  z=+0.75  model=W4  Q=0.35
pass     T4 E=0 above 96   coeff=104.93 ± 0.07  z_vs_96=129
pass     T2 initial vector
```

### Figures
- ![F1](stage-1-figures/F1_xi_vs_W.png)
  **F1.** (a) ξ against W at E = 0 on log–log axes, with 105.05/W² (dashed) and 96/W² (dotted). On this
  scale the 9% gap between the two lines is barely visible; panel (b) carries the precision test.
  (b) ξW² divided by the prediction, against W², at E = 0 (against 105.05), 0.5 and 1.0. Lines are the
  pre-registered fits; diamonds at W² ≈ 0 are the extrapolated intercepts with ±1σ. The error bars
  (about 0.1%) are smaller than the markers. The E = 0.5 point at W = 2 overshoots because at that W
  the band-centre anomaly reaches out to E = 0.5.
- ![F2](stage-1-figures/F2_xi_vs_E.png)
  **F2.** ξ(E) at W = 1. (a) The whole band, against the Thouless parabola. ξ stays finite at and
  beyond the band edges, where the parabola goes to 0. (b) Zoom on |E| ≤ 0.25. The Kappus–Wegner peak
  is about 0.25 wide. ξ(0) = 104.1 lies below 105.05 by the O(W²) correction measured in F1b.
- ![F3](stage-1-figures/F3_lnT_vs_L.png)
  **F3.** ln T through a chain of length L between clean leads at E = 0.5, 10⁵ samples per point.
  (a) ⟨ln T⟩/(−2L/ξ). (b) Var(ln T)/|⟨ln T⟩|. (c) Variance increment between neighbouring L divided by
  the increment of |⟨ln T⟩|. Points for different W are shifted ±4% in L/ξ so they don't hide each
  other.
- ![S1](stage-1-figures/S1_transient.png)
  **S1.** Test 4b, W = 1: ξW²/prediction against the measured length N/ξ, from the same chains with a
  10ξ burn-in (filled) and without (open). Shaded bands are the N = 10⁵ burned values. Both estimators
  sit on the band once N ≳ 50ξ. The gap below 1 is the O(W²) correction, not a transient.

## 2. Walkthrough
1. **Kernels** (`anderson/transfer1d.py`). `log_growth` propagates (ψₙ₊₁, ψₙ) for many chains at
   once, normalises the vector every step, and records the cumulative log-norm at chosen checkpoints.
   γ over any window is then a difference of two checkpoints. This is what lets test 4b compare burned
   and unburned estimates on the same chains.
2. **Transmission.** The disordered segment sits between clean leads at E = −2cos k (the doc's
   convention); T = 1/|(S⁻¹ΠS)₂₂|². It is checked against the single-impurity formula, det Π = 1 and
   flux conservation.
3. **Jobs** (`anderson/stage1.py`, `anderson/jobs.py`). Each job is sized for relative precision ε
   from ε² ≈ ξ/(N·chains), with N ≥ 100ξ and burn-in 10ξ. Every job is one cached `.npz` file whose
   seed is derived from its parameters. The initial-vector jobs share one disorder stream.
4. **Analysis.** The rules (W ≤ 2 for the extrapolation, the W⁴ rule, the 2σ/3σ verdicts, the 5%
   breakdown threshold) were fixed in code before the production run.

## 3. What works well
- Precision is 0.06–0.1% per point for 349 core-s. The whole stage reruns from cache in under 1 s.
- The checkpoint design answers the transient question with a direct, same-chain comparison, not by
  matching separate runs.
- The independent energy scan at W = 1 gives ξ(0) = 104.10 ± 0.11. The extrapolation grid's W = 1
  point gives 0.99205 × 105.045 = 104.21 ± 0.10. The two agree within 0.7σ.
- Your sandbox numbers reproduce to within 0.6σ with an independent code path and random stream.

## 4. Bugs
| # | Cell | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | `tests/test_transfer1d.py`, initial-vector test | The tolerance assumed every chain forgets its start at the average rate e^(−2γ·burn). In fact each chain's growth during burn-in fluctuates (sd of 2S_burn = 6.2), and the worst of 200 chains reached only e^(−8.6). | The test failed (1.5e-5 vs 1e-10). The code was not wrong. | Per-chain check at 50ξ burn-in (max diff 8.7e-17), and a chain-mean check at 10ξ (5e-4 SE). |
| 2 | `.gitignore` | `results/` also matched `docs/results/`. | Stage reports and figures were silently excluded from commits. | Anchored to `/results/`; new test `test_reports_tracked_but_raw_cache_ignored`. |
| 3 | `stage1._extrapolate` | Stored only a and b, not the W⁴ coefficient. | The W⁴ fit curves could not be drawn. | Stores all coefficients. Found before any figure was made. |
| 4 | `plots.py` F2, F3 | A legend handle sat inside the data area; minor tick labels overprinted. | Hard to read. | Shared legend below the panels; minor tick labels removed. |

**The E = 1.0 "marginal" is an artefact of the model choice, not a sign of the π/3 anomaly.** The
pre-registered rule chose the W² model at E = 1.0 (its Q = 0.16 passed the 0.01 threshold). The other
energies needed W⁴. With the same model everywhere, E = 1.0 is −0.7σ. In addition:
- The fine scan shows no feature at E = 1 at W = 1.
- At fixed W, E = 1.0 differs from the mean of E = 0.9 and 1.1 by −1.0σ, 0.0σ, +2.3σ and −2.1σ
  (W = 0.25, 0.5, 1, 2). The signs are mixed, so there is no consistent offset.
- With 6 energies tested, one |z| ≥ 2.5 happens by chance about 7% of the time.

The pre-registered verdict stays "marginal". This explanation is post hoc.

## 5. Method improvements
1. For Stage 3, pre-register one model family and the sensitivity table up front. A rule that picks
   the model separately per energy, as here, makes intercepts hard to compare across energies.
2. At E ≤ 0.7, W = 2 lies inside the band-centre anomaly's range. Adding W = 0.125 would make the
   extrapolation rest less on W = 2. Cost: about 80 core-s per energy.
3. Var(ln T) has an O(1) offset. To test single-parameter scaling, fit the slope of Var against
   |⟨ln T⟩| for L ≥ 3ξ rather than the ratio at one L.

## 6. Suggested order of work
1. Decide the Stage 3 correction-to-scaling form (§7, item 5). It is needed before Stage 3, not Stage 2.
2. Optional: method improvement 2 (about 6 core-min).
3. Stage 2 tests 1–8, then production at 0.3%.

## 7. Changes made
| Before | Problem | Now | Why it matters |
|---|---|---|---|
| Plan used E = 2cos k for the leads | The doc uses E = −2cos k | Doc convention, tested in `test_wavenumber_convention` | Code and doc read the same in Q&A |
| Test 4b planned as separate runs varying N and burn-in | Separate runs compare different disorder, adding noise | Checkpoints in one run give every (burn, N) window on the same chains | The transient constant came out at ±0.03 precision |
| E ∈ {0.5, 1.0} | E = 1 is an anomaly point (Derrida & Gardner 1984) | Added E = 0.7, 0.9, 1.1 and a fine scan at 0.90–1.10 | Separates a π/3 effect from the generic W² correction |
| W ≤ 2 only | The box predicts a breakdown at small ξ | W up to 8; scan to \|E\| = 2.4 | Breakdown is quantified (§1) |
| ln T at one W | The box claims dependence on L/ξ alone | Three W values | Collapse across W tested directly (F3) |
| Metadata in a JSON sidecar (plan) | A sidecar can drift from its data | Metadata stored inside each `.npz` | One atomic write per job |

### Reconciliation with `docs/analytics.tex`
1. **Energy convention** is E = −2t cos k. Adopted; no prediction changes.
2. **"Perturbation theory fails when ξ is a few lattice spacings"** (box). That is true along W at
   fixed E (ξ ≈ 3–5). At the band edge it fails already at ξ ≈ 20, because there the doc's own
   Validity condition ⟨η²⟩ ≪ 1 fails first. Suggested box wording: "…fails when ⟨η²⟩ = W²/(48 sin²k)
   is not small (at the band edges) or ξ is a few lattice spacings."
3. **"Var(ln T) ≃ 2|⟨ln T⟩|"** (box). Measured: it holds for increments once L ≳ 3ξ, and the ratio
   itself approaches 2 slowly (1.83 at L/ξ = 10). Suggested wording: "for L ≫ ξ, d Var/dL = 2 d|⟨ln T⟩|/dL."
4. **Exponent labelling** (Sec. 3.2, for Stage 2). The doc numbers exponents upward (γ₁ is the smallest
   positive one); QR returns them in descending order. Stage 2 will map γ₁ to the last tracked exponent.
5. **Corrections-to-scaling formula (decision needed before Stage 3).** Eq. corr in the doc multiplies
   the irrelevant term by F₁(χ_r M^(1/ν)) and χ_i(w), as Slevin–Ohtsuki do. The form in your brief,
   M^y Σ b_j χ_r^j, has no M^(j/ν) inside the irrelevant term. These are different models. I propose
   implementing the general form, with orders (n_R, m_R) for the relevant part, n_I for F₁ and m_I for
   χ_i. Your brief's form is then n_I = 0 with χ_i expanded to order m_I.
6. **Not checked:** the weak-localization constant a = 1/π² in Sec. 4. It depends on the convention
   (e²/h vs e²/ħ, spin) and enters no numerical test. Worth checking before the Q&A.
