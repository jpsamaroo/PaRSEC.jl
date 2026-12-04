"""Performance figures for the report, from results/results.csv (see parse_results.py).
Each point is the median of the repetitions; error bars span min to max."""
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import figtools as ft
plt.style.use(os.path.join(os.path.dirname(__file__), "report.mplstyle"))

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/parsec-jl-build/results")
df = pd.read_csv(os.path.join(RES, "results.csv"))
df["variant"] = df["variant"].fillna("")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series import assemble, LABEL, FIN
# PaRSEC.jl: the final job only (sections FIN*); the campaign's sections keep DPLASMA and
# Dagger.jl. CPU runs of the final job take the place of the campaign's sections cpu and finegrain.
FULL = df                                   # every row, for the GPU series below
_pj = df.system == "PaRSEC.jl"
_now = df[df.section.isin([FIN + "cpu", FIN + "finegrain"]) & _pj]
df = pd.concat([df[~_pj], _now.assign(section=_now.section.str.replace(FIN, "", regex=False))])
# tiles first written by PaRSEC's workers, one Julia thread (FINnuma: tiles of 512; FINfgnuma: small tiles)
_numa = FULL[FULL.section.isin([FIN + "numa", FIN + "fgnuma"]) & (FULL.system == "PaRSEC.jl") & (FULL.variant == "numa+jt1")]
if len(_numa):
    _n512 = _numa[(_numa.section == FIN + "numa") & (_numa.threads == 64)]
    df = pd.concat([df, _numa[_numa.section == FIN + "fgnuma"].assign(section="finegrain", system="PaRSEC.jl, NUMA-aware tiles",
                                                                       variant=""),
                    _n512.assign(section="finegrain", system="PaRSEC.jl, NUMA-aware tiles", variant="")])
BLUE, ORANGE, GREEN, PURPLE, YELLOW, SKY, BLACK = ft.PALETTE
STY = {  # one look per system, in every figure
    "PaRSEC.jl":     dict(color=BLUE,   marker="o", ls="-",  lw=1.8, zorder=5),
    "DPLASMA (PTG)": dict(color=ORANGE, marker="s", ls="--", lw=1.2, zorder=4),
    "DPLASMA (DTD)": dict(color=GREEN,  marker="^", ls="-.", lw=1.2, zorder=3),
    "Dagger.jl":     dict(color=PURPLE, marker="D", ls=":",  lw=1.2, zorder=3),
    "PaRSEC.jl, NUMA-aware tiles": dict(color=SKY, marker="o", ls="--", lw=1.4, zorder=6, mfc="white"),
}
ORDER = list(STY)

def warm(d):
    """Drop the first run of a configuration when later runs exist: it pays one-time costs
    (CUDA.jl state per worker thread, memory pools) that the report discusses separately."""
    keys = ["section", "system", "variant", "kernel", "threads", "gpus", "n", "nb"]
    nmax = d.groupby(keys)["rep"].transform("max")
    return d[(d.rep > 1) | (nmax == 1)]

def agg(d, by):
    d = warm(d)
    g = d.groupby(by)["gflops"]
    return pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max(), "count": g.count()}).reset_index()

def errbar(ax, x, a, system, label=True, scale=1.0, **kw):
    st = dict(STY[system]); st.update(kw)
    y = a["med"].values / scale
    ax.errorbar(x, y, yerr=[y - a["lo"].values / scale, a["hi"].values / scale - y],
                label=system if label else None, markersize=4, capsize=2, elinewidth=0.7, **st)
    return y

def pow2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))

# DPLASMA (PTG) on GPUs: also its factorisation-only time (taskpool progress), which excludes
# re-reserving GPU memory and pinning the matrix at taskpool creation
core = df[(df.system == "DPLASMA (PTG)") & (df.device == "gpu")].copy()
core["seconds"] = core["seconds_core"].astype(float)
core["gflops"] = np.where(core.kernel == "potrf", core.n ** 3 / 3, 2.0 * core.n ** 3) / core.seconds / 1e9
core["system"] = "DPLASMA (PTG), factorization"
df = pd.concat([df[~((df.system == "DPLASMA (PTG)") & (df.device == "gpu"))],
                df[(df.system == "DPLASMA (PTG)") & (df.device == "gpu")].assign(system="DPLASMA (PTG), whole lifetime"),
                core])
# PaRSEC.jl on GPUs, final job: pageable or pinned host memory (series.py)
_cfg = {"gpu": ("gpu1", [dict(n=n, gpus=1, kernel="potrf") for n in (20480, 40960, 61440)]),
        "multigpu": ("mg", [dict(n=n, gpus=g, kernel="potrf") for g in (1, 2, 4, 8) for n in (61440, 92160)]),
        "gemm": ("gemm", [dict(n=32768, gpus=g, kernel="gemm") for g in (1, 2, 4, 8)])}
df = pd.concat([df] + [assemble(FULL, s, kind, cfgs).assign(section=sec)
                       for s in ("pageable", "pinned") for sec, (kind, cfgs) in _cfg.items()])
STY["DPLASMA (PTG), factorization"] = dict(color=ORANGE, marker="s", ls="--", lw=1.2, zorder=4)
STY["DPLASMA (PTG), whole lifetime"] = dict(color="#F0B48A", marker="s", ls=":", lw=1.0, zorder=3, mfc="white")
STY[LABEL["pinned"]] = dict(color=BLUE, marker="o", ls="-", lw=1.8, zorder=6)
STY[LABEL["pageable"]] = dict(color=SKY, marker="o", ls="-", lw=1.4, zorder=5, mfc="white")
GPU_ORDER = [LABEL["pinned"], LABEL["pageable"], "DPLASMA (PTG), factorization",
             "DPLASMA (PTG), whole lifetime", "Dagger.jl"]

made = []
# ─── CPU strong scaling ──────────────────────────────────────────────────────
cpu = df[(df.section == "cpu") & (df.kernel == "potrf")]
if len(cpu):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
    ref = agg(cpu[cpu.system == "DPLASMA (PTG)"], ["threads"]).set_index("threads")["med"]
    for s in ORDER:
        a = agg(cpu[cpu.system == s], ["threads"]).sort_values("threads")
        if not len(a): continue
        errbar(a1, a.threads, a, s)
        r = a.set_index("threads")["med"] / ref.reindex(a.threads).values
        a2.plot(a.threads, 100 * r.values, label=s, markersize=4, **STY[s])
    th = sorted(cpu.threads.unique())
    pow2_axis(a1, th); pow2_axis(a2, th)
    a1.set_yscale("log"); a1.set_xlabel("CPU threads (cores)"); a1.set_ylabel("GFlop/s (log scale)")
    a2.set_xlabel("CPU threads (cores)"); a2.set_ylabel("% of DPLASMA (PTG) GFlop/s")
    a2.axhline(100, color="0.5", lw=0.7, ls=":")
    a2.set_ylim(0, max(115, a2.get_ylim()[1]))
    for s in ORDER:
        have = set(cpu[cpu.system == s].threads)
        for t in th:
            if t not in have and s.startswith("Dagger"):
                a1.plot([t], [a1.get_ylim()[0] * 1.15], marker="x", color=STY[s]["color"], ms=6, mew=1.4, ls="none")
                why = "rerun queued" if s == "PaRSEC.jl" else "failed"
                a1.annotate(f"{s}\n{why}", (t, a1.get_ylim()[0] * 1.15), xytext=(5, 0), textcoords="offset points",
                            fontsize=6, color=STY[s]["color"], va="center")
    a1.legend(loc="upper left")
    ft.panel_labels([a1, a2], style="nature", x=-0.2)
    ft.save(fig, "fig_cpu_scaling"); plt.close(fig); made.append("fig_cpu_scaling")

# ─── Fine-grained tiles (runtime overhead) ───────────────────────────────────
fg = pd.concat([df[(df.section == "finegrain")], df[(df.section == "cpu") & (df.threads == 64)]])
fg = fg[fg.variant == ""]
if len(fg[fg.section == "finegrain"]):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(wspace=0.34))
    nbs = sorted(fg.nb.unique())
    ntasks = lambda nb: (lambda nt: nt + nt * (nt - 1) + (nt - 2) * (nt - 1) * nt // 6)(16384 // nb)
    dtd = agg(fg[fg.system == "DPLASMA (DTD)"], ["nb"]).set_index("nb")["med"]
    for s in ORDER:
        a = agg(fg[fg.system == s], ["nb"]).sort_values("nb")
        if not len(a): continue
        errbar(a1, a.nb, a, s)
        xs = [nb for nb in a.nb if nb in dtd.index]
        ratio = [dtd[nb] / m for nb, m in zip(a.nb, a.med) if nb in dtd.index]
        a2.plot(xs, ratio, label=s, markersize=4, **STY[s])
    pow2_axis(a1, nbs); pow2_axis(a2, nbs)
    a1.set_yscale("log")
    a1.set_xlabel("tile size nb  (n = 16,384, 64 threads)"); a1.set_ylabel("GFlop/s (log scale)")
    top = a1.secondary_xaxis("top")
    from matplotlib.ticker import FixedFormatter
    top.xaxis.set_major_locator(FixedLocator(nbs)); top.xaxis.set_minor_locator(NullLocator())
    top.xaxis.set_major_formatter(FixedFormatter([f"{ntasks(nb) // 1000}k" if ntasks(nb) >= 10000 else f"{ntasks(nb):,}" for nb in nbs]))
    top.tick_params(labelsize=6.3)
    top.set_xlabel("tasks", fontsize=7, labelpad=2); top.tick_params(length=2)
    a2.set_yscale("log"); a2.axhline(1, color="0.5", lw=0.7, ls=":")
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    a2.set_xlabel("tile size nb"); a2.set_ylabel("time relative to DPLASMA (DTD)")
    a1.legend(loc="lower right")
    ft.panel_labels([a1, a2], style="nature", x=-0.2, y=1.02)
    ft.save(fig, "fig_finegrain"); plt.close(fig); made.append("fig_finegrain")

# ─── One GPU ─────────────────────────────────────────────────────────────────
g1 = df[(df.section == "gpu") & df.system.isin(GPU_ORDER) & ((df.system != "Dagger.jl") | (df.variant == ""))]
if len(g1):
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ns = sorted(g1.n.unique()); systems = [s for s in GPU_ORDER if s in set(g1.system)]
    w = 0.8 / len(systems)
    for k, s in enumerate(systems):
        a = agg(g1[g1.system == s], ["n"]).set_index("n").reindex(ns)
        x = np.arange(len(ns)) + (k - (len(systems) - 1) / 2) * w
        y = a["med"].values / 1e3
        hatch = "////" if "whole" in s else None
        ax.bar(x, y, w * 0.92, color=STY[s]["color"], label=s, edgecolor="white", lw=0.4, hatch=hatch)
        ax.errorbar(x, y, yerr=[y - a["lo"].values / 1e3, a["hi"].values / 1e3 - y], fmt="none", ecolor="0.2", elinewidth=0.6)
        for xi, yi, hi in zip(x, y, a["hi"].values / 1e3):
            if np.isfinite(yi): ax.text(xi, max(yi, hi) + 0.12, f"{yi:.1f}", ha="center", va="bottom", fontsize=5.2)
    ax.set_xticks(np.arange(len(ns))); ax.set_xticklabels([f"n = {n:,}" for n in ns])
    ax.set_ylabel("TFlop/s (one A100)"); ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ft.save(fig, "fig_gpu1"); plt.close(fig); made.append("fig_gpu1")

# ─── Several GPUs: Cholesky and GEMM ─────────────────────────────────────────
mg = df[(df.section == "multigpu") & (df.n == 61440)]
gm = df[(df.section == "gemm")]
if len(mg) or len(gm):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(wspace=0.3))
    for ax, d, title in ((axes[0], mg, "Cholesky, n = 61,440"), (axes[1], gm, "GEMM, n = 32,768")):
        for s in GPU_ORDER:
            ds = d[(d.system == s) & ((d.system != "Dagger.jl") | (d.variant == ""))]
            a = agg(ds, ["gpus"]).sort_values("gpus")
            if not len(a): continue
            errbar(ax, a.gpus, a, s, scale=1e3)
        pow2_axis(ax, [1, 2, 4, 8]); ax.set_xlabel("GPUs (A100-SXM4-80GB)")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("TFlop/s")
    axes[0].set_yscale("log"); axes[1].set_yscale("log")
    for ax in axes:
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(1.5, 120)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    ft.panel_labels(axes, style="nature", x=-0.16)
    ft.save(fig, "fig_multigpu"); plt.close(fig); made.append("fig_multigpu")

# ─── several nodes (MPI, one rank per node) ──────────────────────────────────
dist = FULL[(FULL.section == FIN + "dist_scaling") & (FULL.kernel == "potrf")] if "ranks" in FULL else FULL.iloc[:0]
if len(dist):
    dist = dist[(dist.rep > 1) | (dist.groupby(["system", "ranks"])["rep"].transform("max") == 1)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw=dict(wspace=0.3))
    nodes = sorted(dist.ranks.unique())
    for s in ("PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)"):
        d = dist[dist.system == s]
        if not len(d): continue
        g = d.groupby("ranks")["gflops"]
        a = pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max()}).reset_index().sort_values("ranks")
        errbar(a1, a.ranks, a, s)
        one = a.set_index("ranks")["med"].get(1, np.nan)
        a2.plot(a.ranks, 100 * a["med"] / (one * a.ranks), markersize=4, label=s, **STY[s])
    a1.set_xticks(nodes); a2.set_xticks(nodes)
    a1.set_xlabel("nodes (one MPI rank each)"); a1.set_ylabel("GFlop/s")
    a1.set_ylim(0, a1.get_ylim()[1] * 1.05)
    a2.set_xlabel("nodes (one MPI rank each)"); a2.set_ylabel("parallel efficiency (%)")
    a2.axhline(100, color="0.5", lw=0.7, ls=":"); a2.set_ylim(0, 110)
    a1.legend(loc="upper left", fontsize=6.5)
    ft.panel_labels([a1, a2], style="nature", x=-0.16, y=1.02)
    ft.save(fig, "fig_dist"); plt.close(fig); made.append("fig_dist")

print("made:", made)
