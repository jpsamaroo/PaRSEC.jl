"""Profiling figures: GPU timelines and activity breakdown (from nsys_extract.py output) and
the CPU task profile of PaRSEC.jl (PROFILE lines of results/<FIN>cpuprof.log), all from the
final job (series.FIN) for PaRSEC.jl and from the campaign for DPLASMA and Dagger.jl."""
import os, sys, re, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figtools as ft
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series import latest, FIN
plt.style.use(os.path.join(os.path.dirname(__file__), "report.mplstyle"))
BLUE, ORANGE, GREEN, PURPLE, YELLOW, SKY, BLACK = ft.PALETTE
NSYS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/parsec-jl-build/results/nsys")
RES = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/parsec-jl-build/results")
TRACES = [("PaRSEC.jl, pageable memory (default)", latest("gpu1_nopin")),
          ("PaRSEC.jl, matrix pinned with PaRSEC.pin beforehand", latest("gpu1_prepin")),
          ("DPLASMA (PTG)", "dpl_gpu1"), ("Dagger.jl", "dag_gpu1")]
LANES = [("kernel", "GPU: kernels", BLUE), ("H2D", "GPU: host → GPU", ORANGE), ("D2H", "GPU: GPU → host", GREEN),
         ("pin", "host: page-locking", YELLOW), ("sync", "host: waits for GPU", BLACK)]

def merged(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def load(stem):
    p = os.path.join(NSYS, stem + ".events.csv")
    if not os.path.exists(p): return None, None
    return pd.read_csv(p), json.load(open(os.path.join(NSYS, stem + ".summary.json")))

traces = [(label, *load(stem)) for label, stem in TRACES]
traces = [t for t in traces if t[1] is not None]
made = []
if traces:
    # ─── timelines of the whole timed run ────────────────────────────────────
    tmax = max(t[2]["window_s"] for t in traces)
    fig, axes = plt.subplots(len(traces), 1, figsize=(6.5, 1.12 * len(traces) + 0.45), sharex=True,
                             gridspec_kw=dict(hspace=0.55))
    axes = np.atleast_1d(axes)
    for ax, (label, ev, summ) in zip(axes, traces):
        for k, (kind, name, color) in enumerate(LANES):
            sel = ev.kind == kind
            if kind in ("H2D", "D2H"): sel &= ev.bytes >= 4096      # leave out 8-byte scalar copies
            iv = merged(ev.loc[sel, ["start_s", "end_s"]].values.tolist())
            # widen the short host calls so that they stay visible at print size
            mw = tmax / 5000 if kind in ("pin", "sync") else 0
            ax.broken_barh([(s, max(e - s, mw)) for s, e in iv], (len(LANES) - 1 - k - 0.38, 0.76), color=color, lw=0)
        ax.set_yticks(range(len(LANES) - 1, -1, -1)); ax.set_yticklabels([l[1] for l in LANES], fontsize=6.0)
        ax.set_ylim(-0.6, len(LANES) - 0.4); ax.grid(axis="y", visible=False)
        if label.startswith("DPLASMA"):
            f0 = summ["factorization_start_s"]
            f1 = ev.loc[ev.kind == "kernel", "end_s"].max()
            ax.axvspan(f0, f1, color=SKY, alpha=0.15, lw=0, zorder=0)
        extra = (f"; shaded: factorization = its TIME(s), {f1 - f0:.2f} s"
                 if label.startswith("DPLASMA") else "")
        ax.set_title(f"{label}: {summ['window_s']:.2f} s, GPU computing {100 * summ['kernel_busy_s'] / summ['window_s']:.0f}% of it{extra}",
                     fontsize=7.5, loc="left", pad=2)
        ax.set_xlim(0, tmax * 1.01)
    axes[-1].set_xlabel("time since the start of the timed run (s)")
    ft.save(fig, "fig_gpu_timeline"); plt.close(fig); made.append("fig_gpu_timeline")

    # ─── activity breakdown ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(traces) + 0.8))
    labels = []
    names = ["GPU computing", "GPU only copying", "GPU idle, host page-locking", "GPU idle, other"]
    colors = [BLUE, ORANGE, YELLOW, "0.82"]
    for i, (label, ev, summ) in enumerate(traces):
        w = summ["window_s"]
        parts = [summ["kernel_busy_s"], summ["copy_only_s"], summ["idle_while_pinning_s"],
                 summ["idle_s"] - summ["idle_while_pinning_s"]]
        left = 0
        for v, name, c in zip(parts, names, colors):
            ax.barh(i, v, left=left, color=c, height=0.62, label=name if i == 0 else None, edgecolor="white", lw=0.4)
            if v / w > 0.06:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if c in (BLUE, ORANGE) else "0.15")
            left += v
        labels.append(label)
    ax.set_yticks(range(len(traces))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("seconds of the timed run of one GPU Cholesky (n = 40,960, nb = 2,048, one A100)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    ft.save(fig, "fig_gpu_activity"); plt.close(fig); made.append("fig_gpu_activity")

# ─── eight GPUs: one lane per GPU ────────────────────────────────────────────
MG_TRACES = [("PaRSEC.jl, pageable memory (default)", latest("gpu8_nopin")),
             ("PaRSEC.jl, matrix pinned with PaRSEC.pin beforehand", latest("gpu8_prepin")),
             ("DPLASMA (PTG), whole lifetime: page-locking the matrix, then the factorization", "dpl_gpu8")]
mg = [(label, *load(stem)) for label, stem in MG_TRACES]
mg = [t for t in mg if t[1] is not None]
if mg:
    fig, axes = plt.subplots(len(mg), 1, figsize=(6.5, 1.55 * len(mg) + 0.3), gridspec_kw=dict(hspace=0.75))
    axes = np.atleast_1d(axes)
    for ax, (label, ev, summ) in zip(axes, mg):
        devs = sorted(d for d in ev.device.unique() if d >= 0)
        lanes = ["host: page-locking"] + [f"GPU {d}" for d in devs]
        y = {d: len(devs) - i - 1 for i, d in enumerate(devs)}
        tmax = summ["window_s"]
        pins = merged(ev.loc[ev.kind == "pin", ["start_s", "end_s"]].values.tolist())
        ax.broken_barh([(s, max(e - s, tmax / 3000)) for s, e in pins], (len(devs) - 0.35, 0.7), color=YELLOW, lw=0)
        for d in devs:
            k = merged(ev.loc[(ev.kind == "kernel") & (ev.device == d), ["start_s", "end_s"]].values.tolist())
            ax.broken_barh([(s, e - s) for s, e in k], (y[d] - 0.35, 0.7), color=BLUE, lw=0)
        ax.set_yticks(range(len(devs), -1, -1)); ax.set_yticklabels(lanes, fontsize=5.8)
        ax.set_ylim(-0.6, len(devs) + 0.6); ax.set_xlim(0, tmax * 1.005); ax.grid(axis="y", visible=False)
        busy = [summ.get("kernel_busy_s", 0)]
        ax.set_title(f"{label}: {tmax:.2f} s", fontsize=7.2, loc="left", pad=2)
        ax.set_xlabel("seconds since the start of the timed run", fontsize=7, labelpad=1)
    ft.save(fig, "fig_gpu8_timeline"); plt.close(fig); made.append("fig_gpu8_timeline")

# ─── CPU task profile ────────────────────────────────────────────────────────
pl = os.path.join(RES, FIN + "cpuprof.log")
if os.path.exists(pl):
    rows, wall = [], None
    for line in open(pl):
        if line.startswith("PROFILE ") and " gpus=0 " in line:
            kv = dict(re.findall(r"(\w+)=(\S+)", line)); rows.append(kv)
        if line.startswith("BENCH ") and "device=cpu" in line:
            kv = dict(re.findall(r"(\w+)=(\S+)", line)); wall = (float(kv["seconds"]), int(kv["threads"]))
    if rows and wall:
        d = pd.DataFrame(rows); d["seconds"] = d.seconds.astype(float); d["count"] = d["count"].astype(int)
        d = d.sort_values("seconds", ascending=False)
        t, th = wall
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.45))
        cols = [BLUE, SKY, GREEN, YELLOW]
        a1.barh(d.task.str.rstrip("!"), d.seconds, color=cols[:len(d)])
        for y, (s, c) in enumerate(zip(d.seconds, d["count"])):
            a1.text(s, y, f"  {c} tasks, {1e3 * s / c:.1f} ms each", va="center", fontsize=6.3)
        a1.invert_yaxis(); a1.set_xlabel("time in task bodies, summed over threads (s)")
        a1.set_xlim(0, d.seconds.max() * 1.6); a1.grid(axis="y", visible=False)
        body = d.seconds.sum(); total = t * th
        a2.barh([0], [body], color=BLUE, height=0.5, label="in task bodies (BLAS)")
        a2.barh([0], [total - body], left=[body], color="0.82", height=0.5, label="runtime, waiting, idle")
        a2.text(body / 2, 0, f"{100 * body / total:.1f}%", color="white", ha="center", va="center", fontsize=7)
        a2.set_yticks([]); a2.set_xlabel(f"thread-seconds ({th} threads × {t:.2f} s)")
        a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
        a2.grid(axis="y", visible=False)
        ft.panel_labels([a1, a2], style="nature", x=-0.12)
        ft.save(fig, "fig_cpu_profile"); plt.close(fig); made.append("fig_cpu_profile")
print("made:", made)
