"""M = 14 cost projection from the pilot (scripts/m14_cost_pilot.py) with a retrodiction check.

Usage: python scripts/m14_cost_projection.py PILOT.json
Model (same as stage2.bar_job): steps per replica = (max(min_blocks, c xi / target^2 / block) + burn) blocks,
xi = Lambda M; core time = steps x us/step; wall = LPT schedule on 8 workers (largest job first).
Retrodiction: apply the model to M = 8, 10, 12 with the Stage 2 measured Lambda and c, and compare
with the elapsed_s recorded in the cached Stage 2 jobs.
"""
import heapq, json, math, sys
import numpy as np
from anderson import stage2, jobs

BS, BURN, MINB = stage2.BLOCK_STEPS, stage2.BURN_BLOCKS, stage2.MIN_BLOCKS
WS = [float(w) for w in stage2.GRIDS["full"]["W"]]


def job_seconds(lam, M, c, us, target=0.006):
    blocks = max(MINB, math.ceil(c * lam * M / target**2 / BS))
    return (blocks + BURN) * BS * us * 1e-6


def project(M, lam_of_W, c, us, Ws=WS, reps=4, target=0.006, workers=8):
    js = [job_seconds(lam_of_W(W), M, c, us, target) for W in Ws for _ in range(reps)]
    heap = [0.0] * workers
    for j in sorted(js, reverse=True):
        heapq.heappush(heap, heapq.heappop(heap) + j)
    return dict(n_jobs=len(js), core_h=sum(js) / 3600, wall_min=max(heap) / 60, longest_min=max(js) / 60)


def main(pilot_path):
    p = json.load(open(pilot_path))
    rows = json.load(open("results/full/stage2/analysis.json"))["rows"]
    # ---- retrodiction: M = 8, 10, 12 with Stage 2's own measured Lambda, c and us/step
    print("retrodiction (model vs recorded elapsed_s of the cached jobs):")
    for M in (8, 10, 12):
        lam = {r["W"]: r["Lambda"] for r in rows if r["M"] == M}
        c = np.mean([r["rel_err"] ** 2 * r["steps"] / (r["Lambda"] * M) for r in rows if r["M"] == M])
        actual = sum(json.loads(str(__import__("numpy").load(j.path("full"), allow_pickle=True)["__meta__"]))["elapsed_s"]
                     for W in WS for j in stage2.stage2_jobs("full")[(M, W)]) / 3600
        # steps actually run, for a us/step-free comparison
        steps = sum(r["steps"] for r in rows if r["M"] == M) * 1.0
        model = project(M, lambda W: lam[W], c, stage2.US_PER_STEP[M])["core_h"]
        print(f"  M={M}: c={c:.3f}  model {model:.3f} core-h  recorded {actual:.3f} core-h  ratio {model/actual:.3f}")
    # ---- M = 14 inputs from the pilot
    Wp = [x["W"] for x in p["C"]]; Lp = [x["Lambda"] for x in p["C"]]
    lam14 = lambda W: float(np.interp(W, Wp, Lp))
    c_meas = float(np.mean([x["c"] for x in p["C"]]))
    a = p["A_us_per_step"]
    us_meas = a["14"]["mean"]
    us_cal = us_meas * stage2.US_PER_STEP[12] / a["12"]["mean"]   # scale by today's M=12 vs Stage 2's M=12
    print(f"\nM=14 inputs: c={c_meas:.3f} (Stage 2: 0.91-0.93); us/step measured {us_meas:.0f}, calibrated to the Stage 2 "
          f"machine state {us_cal:.0f} (M=12 today {a['12']['mean']:.0f} vs {stage2.US_PER_STEP[12]})")
    cases = {"calibrated us, c measured": (c_meas, us_cal), "measured us (loaded machine), c measured": (c_meas, us_meas),
             "measured us, c = 1.06 (max of pilot)": (1.06, us_meas)}
    for name, (c, us) in cases.items():
        print(f"\n{name}:")
        for label, Ws in (("full grid W 14-19 (21 pts)", WS), ("W 15.5-17.5 (9 pts)", [w for w in WS if 15.5 <= w <= 17.5]),
                          ("W 16-17.5 (7 pts)", [w for w in WS if 16 <= w <= 17.5])):
            r = project(14, lam14, c, us, Ws=Ws)
            print(f"  {label}: {r['n_jobs']} jobs, {r['core_h']:.2f} core-h, wall {r['wall_min']:.0f} min (longest job {r['longest_min']:.1f} min)")
    # M = 16: only the timing is measured; Lambda from the M=14 curve, c from Stage 2
    us16 = a["16"]["mean"]
    r = project(16, lam14, c_meas, us16)
    print(f"\nM=16 (timing measured {us16:.0f} us/step, Lambda taken from M=14, c measured): {r['core_h']:.1f} core-h, wall {r['wall_min']:.0f} min")
    print("time-per-step exponents (8 workers): 12->14 %.2f, 14->16 %.2f" % (
        math.log(a["14"]["mean"] / a["12"]["mean"]) / math.log(14 / 12), math.log(a["16"]["mean"] / a["14"]["mean"]) / math.log(16 / 14)))


if __name__ == "__main__":
    main(sys.argv[1])
