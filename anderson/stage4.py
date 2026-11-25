"""Stage 4: level-spacing ratio <r~>(W, L) on periodic L^3 cubes (docs/analytics.tex Sec. 6).

Pre-registered criteria: docs/results/stage-4-acceptance.md. Design (option b, approved
2026-11-24): L = 6-14, per-point SE target 0.0012 in <r~> (10 % window), dense W = 13-19.
The independent unit is one realisation; each job stores the per-realisation means.
"""
import numpy as np

from . import levels3d as lv
from .config import MASTER_SEED
from .jobs import Job, load

STAGE = "stage4"
KIND = "levels"
FRACS = (0.10, 0.05)          # 0.10 is the analysis window; 0.05 is the sensitivity check

# Pilot (scripts/stage4_pilot.py, 8 workers): seconds per realisation.
SEC_PER_REAL = {4: 0.0005, 6: 0.0026, 8: 0.018, 10: 0.113, 12: 0.81, 14: 4.15}

# Realisations per dense point: (pilot sd at W = 16.5 / 0.0012)^2, rounded up. L = 14 sd
# extrapolated as L^-1.39 from L = 8-12 (0.020). Batches keep a job under ~2 min so a
# killed run loses little and the pool stays balanced.
N_REAL = {6: 3500, 8: 1400, 10: 700, 12: 480, 14: 300}
BATCH = {6: 3500, 8: 1400, 10: 700, 12: 120, 14: 25}
N_COARSE = 200                # limit points only need ~0.002-0.005 (C1/C2 tolerance 0.01)

# Dense grid extended from the planned 14 down to 13 before any data: the pilot put the
# L = 8/12 crossing at or below W = 15 (deviation from criterion B, approved).
DENSE_W = tuple(float(w) for w in np.arange(13.0, 19.001, 0.25))
# 60-100 added 2026-11-25 AFTER the data, as a follow-up to the C2 failure at W = 30 (diagnostic:
# r~ reaches Poisson by W = 100). They feed only the post-hoc check C2b; C2 stays at W = 30.
COARSE_W = (6.0, 7.0, 8.0, 9.0, 10.0, 22.0, 24.0, 26.0, 30.0, 60.0, 80.0, 100.0)
C2_W = 30.0        # pre-registered localized-limit point ("highest W" when registered)
C2B_W = 100.0      # follow-up point, labelled post hoc

GRIDS = {
    "full": dict(L=(6, 8, 10, 12, 14), dense=DENSE_W, coarse=COARSE_W,
                 n_real=N_REAL, batch=BATCH, n_coarse=N_COARSE),
    "quick": dict(L=(4, 6), dense=(15.0, 16.5, 18.0), coarse=(8.0, 26.0),
                  n_real={4: 40, 6: 40}, batch={4: 20, 6: 20}, n_coarse=20),
}


def _run_levels(p: dict, seed) -> dict:
    """Job body: n_real realisations at (L, W). Out: per-realisation means and counts."""
    rng = np.random.default_rng(seed)
    out = {f: ([], []) for f in FRACS}
    for _ in range(int(p["n_real"])):
        r = lv.realisation_r(int(p["L"]), float(p["W"]), rng, FRACS)
        for f in FRACS:
            out[f][0].append(r[f][0])
            out[f][1].append(r[f][1])
    return {"r10": np.array(out[0.10][0]), "n10": np.array(out[0.10][1]),
            "r05": np.array(out[0.05][0]), "n05": np.array(out[0.05][1])}


def level_job(L: int, W: float, batch: int, n_real: int) -> Job:
    """One batch of realisations. The seed depends on (L, W, batch) only, so changing the
    number of batches never changes an existing batch's stream."""
    return Job(stage=STAGE, kind=KIND, fn=_run_levels,
               params=dict(L=L, W=W, batch=batch, n_real=n_real),
               seed_params=dict(L=L, W=W, batch=batch),
               est_seconds=n_real * SEC_PER_REAL[L])


def stage4_jobs(mode: str) -> dict[tuple, list[Job]]:
    """{(L, W): [batch jobs]} for every grid point of the mode."""
    g = GRIDS[mode]
    out = {}
    for L in g["L"]:
        for W in g["dense"]:
            n, b = g["n_real"][L], g["batch"][L]
            out[(L, W)] = [level_job(L, W, i, min(b, n - i * b)) for i in range(-(-n // b))]
        for W in g["coarse"]:
            n, b = g["n_coarse"], min(g["batch"][L], g["n_coarse"])
            out[(L, W)] = [level_job(L, W, i, min(b, n - i * b)) for i in range(-(-n // b))]
    return out


# ---------------------------------------------------------------- fitter validation (pre-data)

# Truth for synthetic r~ data, built BEFORE production from the pilot only (a test fixture,
# not a result): r_c ~ 0.515; a_01 from the L = 12 slope -0.0069/W at nu = 1.57;
# a_11 = 0.5 makes the L = 6 slope ~ -0.0018 (pilot) via the irrelevant term; a_10 = -0.3
# with y = -2 gives a crossing drift of the size the pilot hints at. Same _basis as Stage 3,
# a_ij order i outer, j inner (n_R = 2, n_I = 1).
R_SYNTH_TRUTH = dict(wc=16.5, nu=1.57, y=-2.0, b=0.0,
                     a=[0.515, -0.0236, 0.0, -0.3, 0.50, 0.0])
SE_TARGET = 0.0012


def dense_layout(Ls=(6, 8, 10, 12, 14), Ws=DENSE_W, se=SE_TARGET):
    """(L, W, se) arrays for the dense production grid at the design SE."""
    L, W = (a.ravel().astype(float) for a in np.meshgrid(Ls, Ws, indexing="ij"))
    return L, W, np.full(L.size, se)


def validate_r_fitter(n_sets: int = 200, **model) -> dict:
    """Stage 3 validate_fitter on the r~ fixture at the production layout and design SE.
    Answers before data: can this design recover W_c, nu, y at all?"""
    from .config import MASTER_SEED
    from .stage3 import validate_fitter
    L, W, se = dense_layout()
    return validate_fitter(L, W, se, n_sets=n_sets, seed=(MASTER_SEED, 4, 1),
                           truth=R_SYNTH_TRUTH, truth_model=dict(n_R=2, n_I=1), **model)


def point_samples(mode: str, key: str = "r10") -> dict[tuple, np.ndarray]:
    """{(L, W): per-realisation mean r~ pooled over batches} from the cache."""
    return {k: np.concatenate([np.asarray(load(j, mode)[key]) for j in js])
            for k, js in stage4_jobs(mode).items()}


# ---------------------------------------------------------------- analysis

STAGE3_WC, STAGE3_WC_SE = 16.68, 0.18     # Stage 3 scaling fit (criterion C5 reference)
STAGE3_NU, STAGE3_NU_SE = 1.58, 0.17      # Stage 3 scaling fit (criterion C6 reference)
BOOT_SEED = (MASTER_SEED, 4, 2)           # independent of the simulation streams
LIMIT_TOL = 0.01                          # C1/C2 tolerance (pre-registered)


def bootstrap_points(samples: dict[tuple, np.ndarray], n_boot: int, seed=BOOT_SEED):
    """Resample realisations within each point.

    In:  {(L, W): per-realisation means}. Out: keys (sorted), mean/se array (n, 2),
    draws (n_boot, n). Points are independent jobs, so each is resampled separately;
    one draw index is one complete dataset for a refit.
    """
    from .seeds import encode_param
    keys = sorted(samples)
    ana = np.array([(samples[k].mean(), samples[k].std(ddof=1) / np.sqrt(samples[k].size))
                    for k in keys])
    draws = np.empty((n_boot, len(keys)))
    for c, (L, W) in enumerate(keys):
        # One stream per (L, W), as for the simulation seeds. Bug (2026-11-25): a single stream
        # in key order meant adding W = 60-100 changed every other point's draws, and C4
        # flipped (pair 10-12: 3.00 -> 2.91 sigma) with no change in its data.
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(L), encode_param(W))))
        x = samples[(L, W)]
        draws[:, c] = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return keys, ana, draws


def error_model_check(mode: str) -> dict:
    """A6, part 1: does the realisation-level SE describe the scatter of batch means?

    Uses points with several batches (L = 12, 14): chi2 of batch means about the pooled
    mean with each batch's own SE. Q far below 0.01 would mean the SE is too small.
    """
    from .stats import chi2_q
    chi2, dof, pulls = 0.0, 0, []
    for (L, W), js in stage4_jobs(mode).items():
        if len(js) < 2 or W not in GRIDS[mode]["dense"]:
            continue
        b = [np.asarray(load(j, mode)["r10"]) for j in js]
        allx = np.concatenate(b)
        for x in b:
            z = (x.mean() - allx.mean()) / (x.std(ddof=1) / np.sqrt(x.size))
            pulls.append(z)
            chi2 += z * z
        dof += len(b) - 1
    pulls = np.array(pulls)
    return dict(chi2=float(chi2), dof=int(dof), Q=chi2_q(chi2, dof) if dof else float("nan"),
                pull_sd=float(pulls.std(ddof=1)) if pulls.size > 1 else float("nan"),
                n_batches=int(pulls.size))


def naive_vs_realisation_se(L: int = 8, W: float = 16.5, n: int = 300,
                            seed=(MASTER_SEED, 4, 3)) -> dict:
    """A6, part 2: how much does treating every r~ value as independent understate the SE?

    Fresh small run (L = 8: ~0.02 s per realisation). Naive SE = sd(all r~)/sqrt(count);
    honest SE = sd(per-realisation means)/sqrt(n). Ratio > 1 means the naive one is too small.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    per, allr = [], []
    for _ in range(n):
        eps = rng.uniform(-W / 2, W / 2, L ** 3)
        ev = np.linalg.eigvalsh(lv.hamiltonian(L, eps).toarray())
        r = lv.r_tilde(lv.central(ev, 0.10))
        r = r[np.isfinite(r)]
        per.append(r.mean())
        allr.append(r)
    allr = np.concatenate(allr)
    naive = allr.std(ddof=1) / np.sqrt(allr.size)
    honest = np.std(per, ddof=1) / np.sqrt(n)
    return dict(L=L, W=W, n_real=n, levels_per_real=int(allr.size // n),
                naive_se=float(naive), realisation_se=float(honest), ratio=float(honest / naive))


def _rough_crossing(Ws, a, b) -> float:
    """Linear-interpolated sign change of b - a nearest the grid centre (nan if none)."""
    d = b - a
    idx = [i for i in range(len(Ws) - 1) if d[i] == 0 or d[i] * d[i + 1] < 0]
    if not idx:
        return float("nan")
    i = min(idx, key=lambda i: abs(Ws[i] - Ws.mean()))
    return float(Ws[i] - d[i] * (Ws[i + 1] - Ws[i]) / (d[i + 1] - d[i]))


def _resolved(w_x: float) -> bool:
    """A crossing counts only if the local fit of the DATA has a root. Bug (2026-11-25): pairs
    8-12 and 12-14 had a grid sign change but no root (curves equal within errors), were
    marked crosses=True with W_x = nan, and the nan made C4 fail for a pair with no value."""
    return bool(np.isfinite(w_x))


def crossings(keys, ana, draws) -> list[dict]:
    """Every size-pair crossing on the dense grid, Stage 3's local-quadratic method (9 points).

    Out: per pair W_x, r_x with bootstrap SEs, the fraction of draws with no root, and
    'crosses' = False when the data curves do not cross inside the dense window.
    """
    from .stage3 import BASE_WINDOW, crossing_with_errors
    col = {k: i for i, k in enumerate(keys)}
    dense = np.array(sorted({W for L, W in keys if W in DENSE_W}))
    Ls = sorted({L for L, _ in keys})
    out = []
    for i, a in enumerate(Ls):
        for b in Ls[i + 1:]:
            ca = [col[(a, W)] for W in dense]
            cb = [col[(b, W)] for W in dense]
            w0 = _rough_crossing(dense, ana[ca, 0], ana[cb, 0])
            if w0 != w0:
                out.append(dict(L=a, L2=b, crosses=False))
                continue
            r = crossing_with_errors(dense, (ana[ca, 0], ana[cb, 0]), (ana[ca, 1], ana[cb, 1]),
                                     draws[:, ca], draws[:, cb], w0, **BASE_WINDOW)
            out.append(dict(L=a, L2=b, crosses=_resolved(r["W_x"]), W_x=r["W_x"], r_x=r["Lambda_x"],
                            W_se=float(np.nanstd(r["W_draws"], ddof=1)),
                            r_se=float(np.nanstd(r["L_draws"], ddof=1)),
                            frac_failed=float(np.mean(~np.isfinite(r["W_draws"]))),
                            W_draws=r["W_draws"], r_draws=r["L_draws"]))
    return out


def scaling_table(keys, ana, draws, ana05=None, draws05=None) -> dict:
    """Stage 3's model selection + bootstrap on the dense r~ data, with stability rows."""
    from .stage3 import select_and_bootstrap
    L = np.array([k[0] for k in keys], float)
    W = np.array([k[1] for k in keys], float)
    dense = np.isin(W, DENSE_W)
    rows = {"all dense (L 6-14, W 13-19)": dict(m=dense),
            "L >= 8": dict(m=dense & (L >= 8)),
            "W 14-18": dict(m=dense & (W >= 14) & (W <= 18)),
            "no irrelevant term": dict(m=dense, n_I=0)}
    table = {}
    for name, cfg in rows.items():
        m = cfg["m"]
        table[name] = select_and_bootstrap(L[m], W[m], ana[m, 0], ana[m, 1], draws[:, m],
                                           n_I=cfg.get("n_I", 1))
        table[name]["n_points"] = int(m.sum())
    if ana05 is not None:
        table["5 % window"] = select_and_bootstrap(L[dense], W[dense], ana05[dense, 0],
                                                   ana05[dense, 1], draws05[:, dense])
        table["5 % window"]["n_points"] = int(dense.sum())
    return table


def _v(ok: bool, marginal: bool = False) -> str:
    return "pass" if ok else ("marginal" if marginal else "FAIL")


def acceptance(keys, ana, cr, sc) -> dict:
    """Criteria C1-C6 exactly as in docs/results/stage-4-acceptance.md."""
    val = {k: ana[i] for i, k in enumerate(keys)}
    Ls = sorted({L for L, _ in keys})
    Wlo, Whi = min(W for _, W in keys), max(W for _, W in keys)
    Lmax = Ls[-1]
    acc = {}
    # C1: lowest W, largest L within 0.01 of GOE, and not moving away with L.
    m, s = val[(Lmax, Wlo)]
    devs = {L: val[(L, Wlo)][0] - lv.GOE_R for L in Ls}
    away = abs(devs[Lmax]) > abs(devs[Ls[-3]]) + 2 * np.hypot(s, val[(Ls[-3], Wlo)][1])
    acc["C1 extended limit"] = dict(verdict=_v(abs(m - lv.GOE_R) <= LIMIT_TOL and not away),
                                    W=Wlo, L=Lmax, r=m, se=s, dev=m - lv.GOE_R,
                                    devs_by_L={int(L): float(d) for L, d in devs.items()})
    # C2: highest W, largest L within 0.01 of Poisson.
    # C2 is pinned to the registered point: max(W) would have moved it when W = 60-100 were added.
    w2 = C2_W if (Lmax, C2_W) in val else Whi
    m, s = val[(Lmax, w2)]
    acc["C2 localized limit"] = dict(verdict=_v(abs(m - lv.POISSON_R) <= LIMIT_TOL),
                                     W=w2, L=Lmax, r=m, se=s, dev=m - lv.POISSON_R)
    if (Lmax, C2B_W) in val:
        m, s = val[(Lmax, C2B_W)]
        acc["C2b localized limit, follow-up (post hoc)"] = dict(
            verdict=_v(abs(m - lv.POISSON_R) <= LIMIT_TOL), W=C2B_W, L=Lmax, r=m, se=s,
            dev=m - lv.POISSON_R, z=(m - lv.POISSON_R) / s)
    # C3: r~ rises with L at W = 14, falls at W = 19, |z| >= 3 for the extreme pair.
    z = {}
    for W in (14.0, 19.0):
        (a, sa), (b, sb) = val[(Ls[0], W)], val[(Lmax, W)]
        z[W] = (b - a) / np.hypot(sa, sb)
    acc["C3 ordering flips"] = dict(verdict=_v(z[14.0] >= 3 and z[19.0] <= -3,
                                               z[14.0] > 0 and z[19.0] < 0),
                                    z_W14=float(z[14.0]), z_W19=float(z[19.0]), pair=(Ls[0], Lmax))
    # C4: every crossing value strictly between the limits, 3 sigma from both.
    cx = [c for c in cr if c["crosses"]]
    inside = [lv.POISSON_R + 3 * c["r_se"] < c["r_x"] < lv.GOE_R - 3 * c["r_se"] for c in cx]
    acc["C4 crossing value"] = dict(verdict=_v(bool(cx) and all(inside)),
                                    n_crossing_pairs=len(cx), n_pairs=len(cr),
                                    r_x_range=(min(c["r_x"] for c in cx), max(c["r_x"] for c in cx))
                                    if cx else None)
    # C5: W_c vs Stage 3 within 2 sigma combined; scaling fit if adequate, else largest pair.
    main = sc["all dense (L 6-14, W 13-19)"]
    if main["chosen"]:
        f, bt = main["result"]["fit"], main["result"]["boot"]
        wc, se, src = f["wc"], bt["wc"]["sd"], f"scaling fit n_R={main['chosen']}"
    else:
        top = next((c for c in cr if c["L"] == Ls[-2] and c["L2"] == Lmax and c["crosses"]), None)
        wc, se, src = (top["W_x"], top["W_se"], f"crossing {Ls[-2]}-{Lmax}") if top else (np.nan, np.nan, "none")
    zc = (wc - STAGE3_WC) / np.hypot(se, STAGE3_WC_SE)
    acc["C5 W_c consistency"] = dict(verdict=_v(abs(zc) <= 2) if zc == zc else "FAIL",
                                     source=src, W_c=wc, se=se, z=float(zc),
                                     note="power: pre-data validation gave fit sd 1.05 for W_c")
    # C6: nu reported; consistency is a bonus, never a failure.
    if main["chosen"]:
        f, bt = main["result"]["fit"], main["result"]["boot"]
        zn = (f["nu"] - STAGE3_NU) / np.hypot(bt["nu"]["sd"], STAGE3_NU_SE)
        acc["C6 nu (report only)"] = dict(verdict="report", nu=f["nu"], se=bt["nu"]["sd"],
                                          z=float(zn), n_bound=bt["n_bound"])
    else:
        acc["C6 nu (report only)"] = dict(verdict="report", nu=None, note="no adequate model")
    return acc


def analyze(mode: str = "full", n_boot: int = 500, n_boot_cross: int = 2000) -> dict:
    """Every Stage 4 analysis from the cache; writes results/{mode}/stage4/analysis.json.

    Out: dict(points, error_model, naive_se, crossings, scaling, accept).
    """
    import json
    from .config import results_dir
    s10, s05 = point_samples(mode, "r10"), point_samples(mode, "r05")
    keys, ana, draws_c = bootstrap_points(s10, n_boot_cross)
    _, ana05, draws05 = bootstrap_points(s05, n_boot, seed=(MASTER_SEED, 4, 4))
    draws = draws_c[:n_boot]
    cr = crossings(keys, ana, draws_c)
    sc = scaling_table(keys, ana, draws, ana05, draws05) if mode == "full" else {}
    res = dict(mode=mode,
               points=[dict(L=L, W=W, r=float(ana[i, 0]), se=float(ana[i, 1]), n=int(s10[(L, W)].size),
                            r05=float(ana05[i, 0]), se05=float(ana05[i, 1]))
                       for i, (L, W) in enumerate(keys)],
               error_model=error_model_check(mode),
               naive_se=naive_vs_realisation_se() if mode == "full" else None,
               crossings=[{k: v for k, v in c.items() if not k.endswith("_draws")} for c in cr],
               scaling=sc)
    res["accept"] = acceptance(keys, ana, cr, sc) if mode == "full" else {}
    path = results_dir(mode) / STAGE / "analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    return res


def load_analysis(mode: str = "full") -> dict:
    """Read analysis.json written by analyze(); raises if missing."""
    import json
    from .config import results_dir
    path = results_dir(mode) / STAGE / "analysis.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m anderson.run stage4` first")
    return json.loads(path.read_text())
