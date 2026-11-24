# M = 14 cost: measured pilot (follow-up to Stage 3)

**M = 14 on the Stage 2 grid (21 W × 4 replicas at 0.6 % each) costs 2.9-3.9 core-h, 22-30 min on 8 workers.**
Nothing was run beyond the pilot. M = 16 costs about 8.6 core-h (about 65 min), twice the earlier
estimate. Scripts: `scripts/m14_cost_pilot.py`, `scripts/m14_cost_projection.py`. Raw pilot:
`results/full/stage3/m14_pilot.json` (gitignored). The pilot took 96 s.

## 1. What was measured (8 concurrent workers, n_qr = 5, as in production)
| quantity | M = 12 | M = 14 | M = 16 |
|---|---|---|---|
| µs per step, today | 363 ± 5 | 605 ± 7 | 1338 ± 7 |
| µs per step, Stage 2 pilot | 310 | – | – |
| time-per-step exponent between sizes | 12→14: 3.31 | 14→16: 5.94 | |

- **The machine was slower today.** M = 12 is 17 % above the Stage 2 value, and the load average
  rose from 3.4 to 11 during the pilot (other processes besides my 8 workers). M = 14 scaled by
  the M = 12 ratio gives **517 µs** (Stage 2 machine state); the raw value is **605 µs**. The
  variance runs (phase C) saw 577-640 µs under the heavier load. The truth for a quiet machine is
  most likely 517-605 µs.
- **Time per step is not a power law up to 16.** The M^3.2 used in the Stage 2 report fits 4-12
  but fails by 14→16 (exponent 5.9). I did not investigate why (cache size is my guess, untested).
  M = 16 rests on one timing of 8 jobs.
- **Variance factor c = 0.917** (8 widths, one replica each, range 0.73-1.06). Stage 2: 0.91-0.93
  at M = 10 and 12. Each single c has about 7-10 % scatter; the mean has about 3 %.
- **Λ_14(W)** (1.2 % each, one replica; used only to size jobs): 1.101, 0.846, 0.651, 0.592, 0.521,
  0.468, 0.433, 0.355 at W = 14, 15, 16, 16.5, 17, 17.5, 18, 19. These are not a result.

## 2. Numerics at M = 14 still hold
Rule from the plan (largest n_qr ≤ 15 matching n_qr = 5 to 1e-8, same disorder):
- n_qr = 5 vs n_qr = 2: ≤ 5.4×10⁻¹² (W = 8, 16.5, 24).
- n_qr = 10 vs 5: 1.4×10⁻⁹, 3.0×10⁻⁸ (fails), 6.6×10⁻⁹. Same as M = 12, so n_qr = 5 stays.

## 3. Projection
Model = the one in `stage2.bar_job` (steps = c·ξ/target²). **Retrodiction check:** applied to
M = 8, 10, 12 with Stage 2's own Λ, c and µs/step, it gives 0.996, 0.928 and 0.950 of the
recorded core time (the model is low by up to 7 %, from block granularity and stopping
overshoot). I add +5 % below.

| scenario (full grid, 84 jobs) | core-h (+5 %) | wall | longest job |
|---|---|---|---|
| 517 µs, c = 0.917 | 2.9 | 22 min | 3.4 min |
| 605 µs, c = 0.917 | 3.4 | 26 min | 4.0 min |
| 605 µs, c = 1.06 | 3.9 | 30 min | 4.6 min |

Subsets (605 µs, c = 0.917, +5 %): W 15.5-17.5 (36 jobs) 1.4 core-h, 11 min; W 16-17.5 (28 jobs)
1.0 core-h, 8 min. M = 16, full grid: 8.6 core-h, about 65 min (Λ_16 taken from the M = 14 curve).

## 4. What this does not tell you
- It is a cost, not a benefit. Whether M = 14 fixes y is untested. A synthetic test can answer
  it before spending 3 core-h: add M = 14 (with the SEs above) to the Stage 3 layout and ask how
  much the bootstrap interval on y shrinks.
- Timing noise from other processes on this machine is about ±17 %. Rerun the pilot on a quiet
  machine if the wall-time matters.
- If the production run exceeds twice its projection the runner stops and reports (existing rule).
