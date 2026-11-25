"""Figures. One style for all stages; every number plotted comes from analysis dicts
built from cached results (anderson/stageN.analyze), never from fresh simulation.

Style: light slide surface; at most 3 categorical series per panel, using the first
three slots of the dataviz reference palette (validated all-pairs for colour-vision
deficiency), each with its own marker as secondary encoding; analytical predictions
are grey dashed lines labelled directly; solid hairline grid; no twin axes.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402

from . import transfer1d as t1  # noqa: E402
from .config import DOCS_RESULTS_DIR, FIGURES_DIR  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")     # slots 1-3: blue, orange, aqua
MARKERS = ("o", "s", "^")
PRED = dict(color=INK2, ls="--", lw=1.4, zorder=1)


def apply_style() -> None:
    """Slide-readable defaults (sizes chosen for a 16:9 slide at full width)."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14, "legend.fontsize": 12,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
        "errorbar.capsize": 0,
    })


def _series(i: int) -> dict:
    """Colour + marker for series i (i < 3; more series must be faceted)."""
    if i >= len(SERIES):
        raise ValueError("at most 3 categorical series per panel; facet instead")
    return dict(color=SERIES[i], marker=MARKERS[i], mec=SURFACE, mew=1.0)


def _save(fig, name: str, out_dir) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # No creation timestamp: identical data must give identical files, so reruns do not
    # show up as spurious diffs in git.
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _panel_label(ax, s: str) -> None:
    ax.text(0.0, 1.03, s, transform=ax.transAxes, fontweight="bold", color=INK, va="bottom")


# ---------------------------------------------------------------- Stage 1

def f1_xi_vs_W(res: dict):
    """F1: (a) xi vs W at E = 0, log-log, with 96/W^2 and 105.05/W^2;
    (b) xi W^2 / prediction vs W^2 with the pre-registered extrapolation fits."""
    ex = res["extrapolation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    rows0 = sorted((r for r in ex["rows"] if r["E"] == 0.0), key=lambda r: r["W"])
    W = np.array([r["W"] for r in rows0])
    a.errorbar(W, [r["xi"] for r in rows0], [r["xi_se"] for r in rows0], ls="none",
               label="numerics, E = 0", **_series(0))
    Wl = np.geomspace(0.2, 10, 100)
    a.plot(Wl, 105.045 / Wl**2, **PRED, label="105.05 / W²  (Kappus–Wegner)")
    a.plot(Wl, 96 / Wl**2, color=INK2, ls=":", lw=1.4, zorder=1, label="96 / W²  (Thouless)")
    a.set(xscale="log", yscale="log", xlabel="disorder W  (units of t)", ylabel="localization length ξ")
    a.legend(loc="lower left", fontsize=11)
    _panel_label(a, "a")

    for i, E in enumerate((0.0, 0.5, 1.0)):
        pts = sorted((r for r in ex["rows"] if r["E"] == E and r["W"] <= 2), key=lambda r: r["W"])
        x = np.array([p["W"] ** 2 for p in pts])
        st = _series(i)
        lab = "E = 0  (vs 105.05)" if E == 0 else f"E = {E}  (vs 96(1−E²/4))"
        b.errorbar(x, [p["ratio"] for p in pts], [p["ratio_se"] for p in pts], ls="none", label=lab, **st)
        fit = ex["fits"][str(E)]
        coef = fit[fit["used"]]["coef"]
        xs = np.linspace(0, 4.1, 100)
        b.plot(xs, np.polyval(coef[::-1], xs), color=st["color"], lw=1.2, alpha=0.8)
        b.errorbar([-0.08 + 0.08 * i], [coef[0]], [fit[fit["used"]]["a_se"]], color=st["color"],
                   marker="D", ms=6, ls="none", mec=SURFACE)
    b.axhline(1.0, **PRED)
    b.set(xlabel="W²", ylabel="ξ W² / prediction", xlim=(-0.3, 4.3))
    b.text(0.05, 1.0035, "prediction (W → 0)", color=INK2, fontsize=11)
    b.legend(loc="lower left", fontsize=11)
    _panel_label(b, "b")
    fig.tight_layout()
    return fig


def f2_xi_vs_E(res: dict):
    """F2: xi(E) at W = 1 across the band with the parabola; zoom on E = 0."""
    rows = res["escan"]["rows"]
    E = np.array([r["E"] for r in rows])
    xi = np.array([r["xi"] for r in rows])
    se = np.array([r["xi_se"] for r in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    Ep = np.linspace(-2, 2, 400)
    for ax, lim in ((a, None), (b, 0.26)):
        sel = np.ones_like(E, bool) if lim is None else np.abs(E) <= lim
        ax.errorbar(E[sel], xi[sel], se[sel], ls="none", label="numerics, W = 1", ms=4 if lim is None else 6,
                    **_series(0))
        Es = Ep if lim is None else np.linspace(-lim, lim, 200)
        ax.plot(Es, 96 * (1 - Es**2 / 4), **PRED, label="96 (1 − E²/4)  (Thouless)")
        ax.set(xlabel="energy E  (units of t)", ylabel="localization length ξ")
    b.axhline(105.045, color=INK2, ls=":", lw=1.4, zorder=1, label="105.05  (Kappus–Wegner, E = 0)")
    a.set_ylim(0, 115)
    b.set_ylim(93.5, 106.5)
    _panel_label(a, "a")
    _panel_label(b, "b   zoom on the band centre")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=12,
               bbox_to_anchor=(0.5, 0.0))
    return fig


def f3_lnT(res: dict):
    """F3: <ln T> and Var(ln T) vs L/xi for three W (single-parameter scaling)."""
    rows = res["lnT"]["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for i, W in enumerate(sorted({r["W"] for r in rows})):
        rs = sorted((r for r in rows if r["W"] == W), key=lambda r: r["L"])
        x = np.array([r["L_over_xi"] for r in rs])
        dodge = 1.04 ** (i - 1)          # display only: +-4 % so equal L/xi do not hide each other
        st, lab = _series(i), f"W = {W}"
        axes[0].errorbar(x * dodge, [r["mean_ratio"] for r in rs], [r["mean_ratio_se"] for r in rs],
                         ls="none", label=lab, **st)
        axes[1].errorbar(x * dodge, [r["var_ratio"] for r in rs], [r["var_ratio_se"] for r in rs],
                         ls="none", label=lab, **st)
        var = np.array([r["var_ratio"] * abs(r["mean"]) for r in rs])
        m = np.abs([r["mean"] for r in rs])
        axes[2].plot(np.sqrt(x[1:] * x[:-1]) * dodge, np.diff(var) / np.diff(m), ls="none", label=lab, **st)
    axes[0].axhline(1.0, **PRED)
    axes[0].set(ylabel="⟨ln T⟩ / (−2L/ξ)", ylim=(0.95, 1.05))
    axes[1].axhline(2.0, **PRED)
    axes[1].set(ylabel="Var(ln T) / |⟨ln T⟩|", ylim=(0, 2.2))
    axes[2].axhline(2.0, **PRED)
    axes[2].set(ylabel="Δ Var(ln T) / Δ|⟨ln T⟩|", ylim=(0, 2.2))
    for ax, lab in zip(axes, ("a", "b", "c   increments between neighbouring L")):
        ax.set(xscale="log", xlabel="L / ξ", xlim=(0.06, 15))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _panel_label(ax, lab)
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="lower right")
    axes[2].legend(loc="lower right")
    fig.tight_layout()
    return fig


def s1_transient(res: dict):
    """S1: no-burn vs burned estimates against chain length, W = 1 (test 4b)."""
    rows = [g for g in res["growth"]["rows"] if g["W"] == 1.0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, g in enumerate(sorted(rows, key=lambda g: g["E"])):
        st = _series(i)
        t = [r for r in g["table"] if "ratio_noburn" in r and "ratio_burn" in r]
        n = np.array([r["N_over_xi"] for r in t])
        ax.axhspan(g["ratio_inf"] - g["ratio_inf_se"], g["ratio_inf"] + g["ratio_inf_se"],
                   color=st["color"], alpha=0.15, lw=0)
        ax.errorbar(n, [r["ratio_burn"] for r in t], [r["ratio_burn_se"] for r in t], ls="none",
                    label=f"E = {g['E']}, burn 10ξ", **st)
        ax.errorbar(n * 1.08, [r["ratio_noburn"] for r in t], [r["ratio_noburn_se"] for r in t],
                    ls="none", color=st["color"], marker=st["marker"], mfc=SURFACE, mew=1.5,
                    label=f"E = {g['E']}, no burn")
    ax.axhline(1.0, **PRED)
    ax.set(xscale="log", xlabel="measured length N / ξ", ylabel="ξ W² / prediction  (W = 1)")
    ax.legend(loc="lower right", fontsize=10, ncol=2)
    fig.tight_layout()
    return fig


def stage1_figures(res: dict, mode: str) -> None:
    """Write F1-F3 and S1 for Stage 1 (full: docs/results/stage-1-figures; quick: figures/quick)."""
    apply_style()
    out = DOCS_RESULTS_DIR / "stage-1-figures" if mode == "full" else FIGURES_DIR / "quick"
    for name, f in (("F1_xi_vs_W", f1_xi_vs_W), ("F2_xi_vs_E", f2_xi_vs_E),
                    ("F3_lnT_vs_L", f3_lnT), ("S1_transient", s1_transient)):
        _save(f(res), name, out)


# ---------------------------------------------------------------- Stage 2

# M is ordered (a size), so it takes one hue with monotone lightness (dataviz
# "ordinal" ramp, blue steps 250-650: the light end stays >= 2:1 on the surface).
# One step per M; even and odd M go in separate facets, so neighbouring curves in a
# panel are two steps (>= 100) apart.
ORDINAL_BLUE = {4: "#86b6ef", 5: "#6da7ec", 6: "#5598e7", 7: "#3987e5", 8: "#2a78d6",
                9: "#256abf", 10: "#1c5cab", 11: "#184f95", 12: "#104281",
                14: "#0b3266"}   # 14 added for Stage 4 (one ramp step darker than 12)
SIZE_MARKERS = ("o", "s", "^", "D", "v")


def f4_lambda_vs_W(res: dict):
    """F4: Lambda_M(W) for every M (even | odd facets), with the benchmark crossing
    drawn for comparison only."""
    from .benchmarks import SLEVIN_OHTSUKI_1999 as so
    rows = res["rows"]
    Ms = res["grid"]["M"]
    facets = [m for m in (("even", [M for M in Ms if M % 2 == 0]),
                          ("odd", [M for M in Ms if M % 2 == 1])) if m[1]]
    fig, axes = plt.subplots(1, len(facets), figsize=(6.2 * len(facets), 4.8), sharey=True,
                             squeeze=False)
    for ax, (name, sizes) in zip(axes[0], facets):
        for i, M in enumerate(sizes):
            rs = sorted((r for r in rows if r["M"] == M), key=lambda r: r["W"])
            ax.errorbar([r["W"] for r in rs], [r["Lambda"] for r in rs], [r["Lambda_se"] for r in rs],
                        color=ORDINAL_BLUE[M], marker=SIZE_MARKERS[i % 5], mec=SURFACE, mew=0.8,
                        ms=6, lw=1.4, label=f"M = {M}")
        ax.axvline(so["W_c"], color=INK2, ls=":", lw=1.2, zorder=0)
        ax.axhline(so["Lambda_c"], color=INK2, ls=":", lw=1.2, zorder=0)
        ax.set(xlabel="disorder W  (units of t)")
        ax.legend(loc="upper right", fontsize=11)
        _panel_label(ax, f"{'ab'[facets.index((name, sizes))]}   {name} M")
    axes[0][0].set_ylabel(r"$\Lambda_M = \xi_M\,/\,M$")
    # Right of the crossing, under the legend and above the curves (no data there).
    axes[0][0].text(so["W_c"] + 0.08, 0.52, "Slevin–Ohtsuki 1999\n(comparison only)\n"
                    rf"$W_c$ = {so['W_c']},  $\Lambda_c$ = {so['Lambda_c']}",
                    transform=matplotlib.transforms.blended_transform_factory(
                        axes[0][0].transData, axes[0][0].transAxes),
                    color=INK2, fontsize=10, va="top")
    fig.tight_layout()
    return fig


def s2_error_model(res: dict):
    """S2: (a) leave-one-out replica pulls vs N(0, 1); (b) SE after merging m blocks,
    relative to m = 1 (a plateau at 1 means blocks are longer than the correlations)."""
    rows = res["rows"]
    err = res["error_model"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    pulls = np.concatenate([r["pulls"] for r in rows])
    a.hist(pulls, bins=np.linspace(-4, 4, 33), density=True, color=SERIES[0], alpha=0.85,
           edgecolor=SURFACE, lw=1.0, label=f"{pulls.size} replica pulls")
    x = np.linspace(-4, 4, 200)
    a.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), **PRED, label="N(0, 1)")
    a.set(xlabel=r"pull  $(\gamma_r - \gamma_{\mathrm{others}})\,/\,\sigma$", ylabel="density")
    a.text(0.02, 0.95, f"χ² = {err['chi2']:.0f} / {err['dof']} dof,  Q = {err['Q']:.2f}\n"
           f"pull sd = {err['pull_sd']:.3f}", transform=a.transAxes, va="top", color=INK, fontsize=11)
    a.legend(loc="upper right", fontsize=11)
    _panel_label(a, "a")
    Ms = res["grid"]["M"]
    groups = [M for M in (min(Ms), Ms[len(Ms) // 2], max(Ms))]
    groups = list(dict.fromkeys(groups))
    for i, M in enumerate(groups):
        rs = [r for r in rows if r["M"] == M]
        ms = sorted(int(k) for k in rs[0]["se_ratio"])
        v = np.array([[r["se_ratio"][m] if m in r["se_ratio"] else r["se_ratio"][str(m)] for m in ms]
                      for r in rs])
        b.errorbar(np.array(ms) * 1.05 ** (i - 1), v.mean(0), v.std(0, ddof=1) / np.sqrt(len(rs)),
                   label=f"M = {M}", lw=1.4, **_series(i))
    b.axhline(1.0, **PRED)
    b.set(xscale="log", xlabel=f"blocks merged  (block = {res['block_steps']} steps)",
          ylabel="SE(merged) / SE(single block)")
    b.set_xticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.legend(loc="upper left", fontsize=11)
    _panel_label(b, "b")
    fig.tight_layout()
    return fig


def s3_lambda_vs_M(res: dict):
    """S3: Lambda_M vs M at the window edges and the middle (Sec. 3.3 limits)."""
    rows = res["rows"]
    Ws = res["grid"]["W"]
    picks = list(dict.fromkeys([Ws[0], Ws[len(Ws) // 2], Ws[-1]]))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, W in enumerate(picks):
        rs = sorted((r for r in rows if r["W"] == W), key=lambda r: r["M"])
        ax.errorbar([r["M"] for r in rs], [r["Lambda"] for r in rs], [r["Lambda_se"] for r in rs],
                    lw=1.4, label=f"W = {W}", **_series(i))
    ax.set(xlabel="bar width M", ylabel=r"$\Lambda_M = \xi_M\,/\,M$")
    ax.set_xticks(res["grid"]["M"])
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return fig


def stage2_figures(res: dict, mode: str) -> None:
    """Write F4, S2, S3 (full: docs/results/stage-2-figures; quick: figures/quick)."""
    apply_style()
    out = DOCS_RESULTS_DIR / "stage-2-figures" if mode == "full" else FIGURES_DIR / "quick"
    for name, f in (("F4_Lambda_vs_W", f4_lambda_vs_W), ("S2_error_model", s2_error_model),
                    ("S3_Lambda_vs_M", s3_lambda_vs_M)):
        _save(f(res), name, out)


# ---------------------------------------------------------------- Stage 3

def f5_crossings(res: dict):
    """F5: crossings W_x and Lambda_x of every size pair, by gap in M (3 series), with errors."""
    pairs = res["crossings"]["pairs"]
    from .benchmarks import SLEVIN_OHTSUKI_1999 as so
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for ax, (key, err, lab, ref) in zip(axes, (("W_x", "W_se", r"crossing $W_x$", so["W_c"]),
                                               ("Lambda_x", "L_se", r"crossing $\Lambda_x$", so["Lambda_c"]))):
        for i, gap in enumerate((1, 2, 4)):
            ps = [p for p in pairs if p["M2"] - p["M"] == gap]
            ax.errorbar([p["M"] + 0.12 * (i - 1) for p in ps], [p[key] for p in ps], [p[err] for p in ps],
                        label=f"M' = M + {gap}", lw=1.2, ms=6, **_series(i))
        ax.axhline(ref, color=INK2, ls=":", lw=1.2, zorder=0)
        ax.set(xlabel="smaller size M of the pair", ylabel=lab)
    axes[0].set_ylim(15.8, 17.1)
    axes[1].set_ylim(0.52, 0.64)
    axes[0].legend(loc="lower right", fontsize=11)
    axes[0].text(4.0, 17.0, "dotted: Slevin–Ohtsuki 1999 (comparison only)", color=INK2, fontsize=10, va="top")
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b")
    fig.tight_layout()
    return fig


def f6_slope(res: dict):
    """F6: |dLambda/dW| vs M at W* (log-log) with the fit, and 1/nu across the stability rows."""
    t = res["slope"]["table"]
    b = t["base (M 4-12)"]
    M, s, se = np.array(b["M"], float), -np.array(b["slope"]), np.array(b["slope_se"])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    ax = axes[0]
    ax.errorbar(M, s, se, ls="none", **_series(0), label="data")
    inv = b["fit"]["inv_nu"]
    a = np.exp(np.mean(np.log(s) - inv * np.log(M)))
    xs = np.linspace(3.6, 13, 50)
    ax.plot(xs, a * xs**inv, color=SERIES[0], lw=1.6, label=rf"fit: $1/\nu$ = {inv:.3f} ± {b['fit']['se']:.3f}")
    m8 = float(np.exp(np.mean(np.log(s))))
    ax.plot(xs, m8 * (xs / np.exp(np.mean(np.log(M)))) ** 1.0, **PRED)
    ax.text(9.0, 0.076, r"$\nu$ = 1 (one loop)", color=INK2, fontsize=11)
    ax.set(xscale="log", yscale="log", xlabel="bar width M",
           ylabel=r"$|\partial\Lambda_M/\partial W|$ at $W^*$")
    ax.set_xticks([4, 6, 8, 12]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([0.06, 0.08, 0.1, 0.12]); ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=11)
    ax2 = axes[1]
    names = list(t)
    y = np.arange(len(names))[::-1]
    vals = [t[n]["fit"]["inv_nu"] for n in names]; errs = [t[n]["fit"]["se"] for n in names]
    ax2.errorbar(vals, y, xerr=errs, ls="none", **_series(0))
    ax2.axvline(1 / 1.57, **PRED); ax2.axvline(1.0, **PRED)
    ax2.text(1 / 1.57 + 0.005, y[0] + 0.6, r"$\nu$ = 1.57", color=INK2, fontsize=10)
    ax2.set_yticks(y); ax2.set_yticklabels(names, fontsize=10)
    ax2.set(xlabel=r"$1/\nu$ from the slope fit", xlim=(0.55, 1.05))
    ax2.text(0.995, y[0] + 0.6, r"$\nu$ = 1", color=INK2, fontsize=10, ha="right")
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b")
    fig.tight_layout()
    return fig


def f7_collapse(res: dict):
    """F7: data collapse with the chosen scaling model; points coloured by M, master curve grey."""
    c = res["collapse"]
    sc = res["scaling"]["table"]["all data (M 4-12, W 14-19)"]
    f = sc["result"]["fit"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    Ms = np.array(c["M"])
    ax = axes[0]
    for M in sorted(set(Ms)):
        m = Ms == M
        ax.plot(np.array(c["x"])[m], np.array(c["y"])[m], ls="none", marker="o", ms=4.5,
                color=ORDINAL_BLUE[int(M)], mec=SURFACE, mew=0.4, label=f"M = {int(M)}")
    ax.plot(c["x_master"], c["y_master"], color=INK2, lw=1.4, zorder=1)
    ax.set(xlabel=r"$\chi_r\,M^{1/\nu}$", ylabel=r"$\Lambda_M$ minus irrelevant terms")
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    ax.text(0.03, 0.05, rf"$W_c$ = {f['wc']:.2f},  $\nu$ = {f['nu']:.2f},  $n_R$ = {sc['chosen']}",
            transform=ax.transAxes, color=INK2, fontsize=11)
    ax2 = axes[1]
    ax2.hist(c["resid"], bins=np.linspace(-4, 4, 33), color=SERIES[0], edgecolor=SURFACE)
    g = np.linspace(-4, 4, 100)
    ax2.plot(g, len(c["resid"]) * 0.25 * np.exp(-g**2 / 2) / np.sqrt(2 * np.pi), **PRED)
    ax2.set(xlabel="residual (data − master) / SE", ylabel="points")
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b")
    fig.tight_layout()
    return fig


def s4_stability(res: dict):
    """S4: W_c and nu (chosen model) in every stability row; rows where > 25 % of the
    bootstrap refits end on a bound are drawn hollow (the parameters are not constrained)."""
    t = res["scaling"]["table"]
    names = [n for n in t if t[n]["chosen"]]
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    from .benchmarks import SLEVIN_OHTSUKI_1999 as so
    for ax, (k, lab, ref) in zip(axes, (("wc", r"$W_c$", so["W_c"]), ("nu", r"$\nu$", so["nu"]),
                                        ("y", r"$y$", None))):
        for yi, n in zip(y, names):
            r = t[n]["result"]
            if k not in r["boot"]:
                continue
            bad = r["boot"]["n_bound"] / res["scaling"]["n_boot"] > 0.25
            ax.errorbar(r["fit"][k], yi, xerr=r["boot"][k]["sd"], ls="none", marker="o",
                        color=SERIES[0] if not bad else INK2, mfc=SURFACE if bad else SERIES[0], mew=1.4)
        if ref:
            ax.axvline(ref, color=INK2, ls=":", lw=1.2, zorder=0)
        ax.set(xlabel=lab)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{n}  (n_R={t[n]['chosen']})" for n in names], fontsize=10)
    axes[1].set_xlim(0.4, 3.6); axes[0].set_xlim(15.8, 17.8)
    fig.tight_layout()
    return fig


def stage3_figures(res: dict, mode: str) -> None:
    """Write F5-F7, S4 (full: docs/results/stage-3-figures; quick: figures/quick)."""
    apply_style()
    out = DOCS_RESULTS_DIR / "stage-3-figures" if mode == "full" else FIGURES_DIR / "quick"
    for name, f in (("F5_crossings", f5_crossings), ("F6_slope", f6_slope),
                    ("F7_collapse", f7_collapse), ("S4_stability", s4_stability)):
        _save(f(res), name, out)


# ---------------------------------------------------------------- Stage 4: level ratios

GOE_R, POISSON_R = 0.5307, 2 * np.log(2) - 1     # same values as anderson/levels3d.py


def _r_curves(res):
    pts = res["points"]
    Ls = sorted({p["L"] for p in pts})
    return pts, Ls


def f8_r_vs_W(res: dict):
    """F8: <r~>(W) for every L. a: full range with the GOE / Poisson limits; b: zoom on the
    dense window with the Stage 3 W_c (transfer matrix) as a band."""
    pts, Ls = _r_curves(res)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw=dict(width_ratios=[1, 1.2]))
    for ax, dense_only in zip(axes, (False, True)):
        for i, L in enumerate(Ls):
            ps = sorted((p for p in pts if p["L"] == L and (not dense_only or 13 <= p["W"] <= 19)),
                        key=lambda p: p["W"])
            ax.errorbar([p["W"] for p in ps], [p["r"] for p in ps], [p["se"] for p in ps],
                        color=ORDINAL_BLUE[L], marker=SIZE_MARKERS[i % 5], mec=SURFACE, mew=0.8,
                        ms=5 if dense_only else 6, lw=1.2, label=f"L = {L}")
        ax.set(xlabel="disorder W  (units of t)")
    ax = axes[0]
    # Poisson label sits left of centre: the W = 60-100 points lie on the line at the right.
    for v, lab, x, ha in ((GOE_R, "GOE 0.531", 0.98, "right"), (POISSON_R, "Poisson 0.386", 0.30, "left")):
        ax.axhline(v, **PRED)
        ax.text(x, v + 0.004, lab, color=INK2, fontsize=10, ha=ha, va="bottom",
                transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    # Log W: the follow-up points reach W = 100; a linear axis would crush W = 6-30.
    ax.set_xscale("log")
    ax.set_xticks([6, 10, 16.5, 30, 60, 100])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"$\langle \tilde r \rangle$  (central 10 % of levels)")
    ax.legend(loc="lower left", fontsize=10)
    ax = axes[1]
    ax.axvspan(16.68 - 0.18, 16.68 + 0.18, color=GRID, zorder=0)
    ax.text(16.68, 0.995, "Stage 3 $W_c$ = 16.68 ± 0.18", transform=matplotlib.transforms.blended_transform_factory(
        ax.transData, ax.transAxes), color=INK2, fontsize=10, ha="center", va="top")
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b   zoom")
    fig.tight_layout()
    return fig


def f9_r_crossings(res: dict):
    """F9: crossings of <r~> curves for every size pair vs the smaller size, by size gap
    (gap 2, 4, >= 6: three series). a: W_x with the Stage 3 W_c band; b: r_x with limits."""
    cr = [c for c in res["crossings"] if c["crosses"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    groups = (("L' = L + 2", lambda g: g == 2), ("L' = L + 4", lambda g: g == 4),
              ("L' ≥ L + 6", lambda g: g >= 6))
    for ax, (key, err) in zip(axes, (("W_x", "W_se"), ("r_x", "r_se"))):
        for i, (lab, sel) in enumerate(groups):
            cs = [c for c in cr if sel(c["L2"] - c["L"])]
            if cs:
                ax.errorbar([c["L"] + 0.15 * (i - 1) for c in cs], [c[key] for c in cs],
                            [c[err] for c in cs], label=lab, lw=1.2, ms=6, ls="none", **_series(i))
        ax.set(xlabel="smaller size L of the pair")
    axes[0].axhspan(16.68 - 0.18, 16.68 + 0.18, color=GRID, zorder=0)
    axes[0].axhline(16.68, color=INK2, ls=":", lw=1.2, zorder=0)
    axes[0].set_ylabel(r"crossing $W_x$")
    axes[0].text(0.02, 0.97, "band: Stage 3 $W_c$ = 16.68 ± 0.18", transform=axes[0].transAxes,
                 color=INK2, fontsize=10, va="top")
    axes[0].legend(loc="lower right", fontsize=11)
    axes[1].set_ylabel(r"crossing $\langle \tilde r \rangle_x$")
    for v, lab in ((GOE_R, "GOE"), (POISSON_R, "Poisson")):
        axes[1].axhline(v, **PRED)
    n_no = sum(not c["crosses"] for c in res["crossings"])
    if n_no:
        axes[0].text(0.02, 0.03, f"{n_no} pair(s): no resolvable crossing in W 13–19", transform=axes[0].transAxes,
                     color=INK2, fontsize=10)
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b")
    fig.tight_layout()
    return fig


def s5_r_stability(res: dict):
    """S5: W_c and nu from the r~ scaling fit for each stability row (bootstrap 68 % intervals),
    with the Stage 3 values as bands. Rows without an adequate model are listed, not drawn."""
    tab = res["scaling"]
    rows = [(n, t) for n, t in tab.items() if t.get("chosen")]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 0.6 * max(len(tab), 3) + 1.6), sharey=True)
    names = list(tab)
    for ax, (k, ref, rse) in zip(axes, (("wc", 16.68, 0.18), ("nu", 1.58, 0.17))):
        ax.axvspan(ref - rse, ref + rse, color=GRID, zorder=0)
        for n, t in rows:
            f, b = t["result"]["fit"], t["result"]["boot"][k]
            y = names.index(n)
            ax.errorbar([f[k]], [y], xerr=[[f[k] - b["lo"]], [b["hi"] - f[k]]], color=SERIES[0],
                        marker="o", mec=SURFACE, ms=6, lw=1.4)
        ax.set(xlabel={"wc": r"$W_c$", "nu": r"$\nu$"}[k])
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([n + ("" if tab[n].get("chosen") else "  (no adequate model)") for n in names])
    axes[0].invert_yaxis()
    _panel_label(axes[0], "a"); _panel_label(axes[1], "b")
    fig.tight_layout()
    return fig


def stage4_figures(res: dict, mode: str) -> None:
    """Write F8, F9, S5 (full: docs/results/stage-4-figures; quick: figures/quick)."""
    apply_style()
    out = DOCS_RESULTS_DIR / "stage-4-figures" if mode == "full" else FIGURES_DIR / "quick"
    figs = [("F8_r_vs_W", f8_r_vs_W), ("F9_r_crossings", f9_r_crossings)]
    if res.get("scaling"):
        figs.append(("S5_r_stability", s5_r_stability))
    for name, f in figs:
        _save(f(res), name, out)
