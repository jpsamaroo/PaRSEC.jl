# Data-driven tables. Executed inside results_text.py before findings.py / narrative.py.
def _c(v): return fmt(v, "", 1 if v < 100 else 0) if v == v else "–"
def _k(*key): return K.get(key, float("nan"))

CPU_TABLE = [["threads", "PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl", "PaRSEC.jl / PTG"]]
for t in (1, 8, 32, 64, 128):
    CPU_TABLE.append([str(t)] + [_c(_k("cpu", s, t)) for s in ("PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl")] +
                     [pct(_k("cpu", "PaRSEC.jl", t), _k("cpu", "DPLASMA (PTG)", t))])

FG_TABLE = [["tile size", "tasks", "PaRSEC.jl", "PaRSEC.jl, NUMA-aware tiles", "DPLASMA (DTD)", "DPLASMA (PTG)", "Dagger.jl"]]
for nb in (1024, 512, 256, 128):
    nt_ = 16384 // nb
    FG_TABLE.append([str(nb), f"{nt_ + nt_ * (nt_ - 1) + (nt_ - 2) * (nt_ - 1) * nt_ // 6:,}"] +
                    [_c(_k(*k)) for k in (("fg", "PaRSEC.jl", nb), ("fg", "PaRSEC.jl numa", nb), ("fg", "DPLASMA (DTD)", nb),
                                          ("fg", "DPLASMA (PTG)", nb), ("fg", "Dagger.jl", nb))])

# cost per task: the inserting thread with empty task bodies, and the whole graph
def _s(v, nd=2): return f"{v:.{nd}f}" if v == v else "–"
INS_TABLE = [["", "tiles of 256 (45,760 tasks)", "tiles of 128 (357,760 tasks)"],
    ["empty bodies: all tasks inserted (s)", _s(ins("empty", 256, "insert_s")), _s(ins("empty", 128, "insert_s"))],
    ["empty bodies: inserted and run (s)", _s(ins("empty", 256)), _s(ins("empty", 128))],
    ["empty bodies: µs per task", _s(1e6 * ins("empty", 256) / 45760), _s(1e6 * ins("empty", 128) / 357760)],
    ["MKL bodies, tiles written by Julia: inserted and run (s)", _s(ins("mkl", 256)), _s(ins("mkl", 128))],
]

def _row(label, vals, f=tf): return [label] + [f(v) for v in vals]
GPU1_TABLE = [["n", "PaRSEC.jl pageable", "PaRSEC.jl pinned", "DPLASMA fact.", "DPLASMA lifetime", "Dagger.jl"]]
for n in (20480, 40960, 61440):
    GPU1_TABLE.append([f"{n:,}"] + [tf(K[k]) for k in (("gpu", "pageable", n), ("gpu", "pinned", n),
                                                       ("gpu", "DPLASMA (PTG)", n), ("gpu", "DPLASMA (PTG) all", n),
                                                       ("gpu", "Dagger.jl", n))])

MG_TABLE = [["", "GPUs", "PaRSEC.jl pageable", "PaRSEC.jl pinned", "DPLASMA fact.", "DPLASMA lifetime", "Dagger.jl"]]
for kind, name in (("mg", "Cholesky"), ("gemm", "GEMM")):
    for gp in (1, 2, 4, 8):
        MG_TABLE.append([name if gp == 1 else "", str(gp)] +
                        [tf(K[(kind, s_, gp)]) for s_ in ("pageable", "pinned", "DPLASMA (PTG)", "DPLASMA (PTG) all", "Dagger.jl")])
MG_TABLE.append(["Cholesky, n = 92,160", "8"] + [tf(K[("mg92", s_)]) for s_ in ("pageable", "pinned", "DPLASMA (PTG)", "DPLASMA (PTG) all", "Dagger.jl")])

# page-locking: PaRSEC.pin (one call per tile, PIN lines) and DPLASMA (the whole matrix, traces)
REG_TABLE = []
if PIN or REG:
    REG_TABLE = [["what is page-locked", "GPUs", "data (GB)", "calls", "register (s)", "per 32 MB tile (ms)", "GB/s", "unregister (s)"]]
    for gp in sorted(PIN):
        d_ = PIN[gp]
        REG_TABLE.append(["PaRSEC.pin, one call per tile", str(gp), f"{d_['GB']:.1f}", str(d_["tiles"]), f"{d_['pin_s']:.2f}",
                          f"{d_['ms_per_tile']:.1f}", f"{d_['GB'] / d_['pin_s']:.1f}", f"{d_['unpin_s']:.2f}"])
    for r_ in REG:
        REG_TABLE.append([r_["system"], str(r_["gpus"]), f"{r_['GB']:.1f}", str(r_["calls"]), f"{r_['register_s']:.2f}", "–",
                          f"{r_['GB_per_s']:.1f}", f"{r_['unregister_s']:.2f}"])

NUMA_TABLE = []
if any(K[("numa", v_, t)] == K[("numa", v_, t)] for v_ in ("", "numa", "jt1", "numa+jt1") for t in (64, 128)):
    NUMA_TABLE = [["PaRSEC.jl", "64 threads", "128 threads"]]
    labels = {"": "16 Julia threads, tiles written by Julia", "numa": "16 Julia threads, tiles written by PaRSEC's workers",
              "jt1": "1 Julia thread, tiles written by Julia", "numa+jt1": "1 Julia thread, tiles written by PaRSEC's workers"}
    for v_, name in labels.items():
        NUMA_TABLE.append([name, fmt(K[("numa", v_, 64)]), fmt(K[("numa", v_, 128)])])
    NUMA_TABLE.append(["DPLASMA (PTG), for reference", fmt(K[("cpu", "DPLASMA (PTG)", 64)]), fmt(K[("cpu", "DPLASMA (PTG)", 128)])])

NSYS_TABLE = []
summ = {lab: nsys(stem) for lab, stem in (("PaRSEC.jl, pageable", latest("gpu1_nopin")),
                                           ("PaRSEC.jl, pinned", latest("gpu1_prepin")),
                                           ("DPLASMA (PTG)", "dpl_gpu1"), ("Dagger.jl", "dag_gpu1"))}
summ = {k: v for k, v in summ.items() if v}
if summ:
    NSYS_TABLE = [[""] + list(summ)]
    def row(name, f): NSYS_TABLE.append([name] + [f(v) for v in summ.values()])
    row("timed run (s)", lambda v: f"{v['window_s']:.2f}")
    row("GPU computing (s)", lambda v: f"{v['kernel_busy_s']:.2f}")
    row("GPU only copying (s)", lambda v: f"{v['copy_only_s']:.2f}")
    row("GPU idle, host page-locking (s)", lambda v: f"{v['idle_while_pinning_s']:.2f}")
    row("GPU idle otherwise (s)", lambda v: f"{v['idle_s'] - v['idle_while_pinning_s']:.2f}")
    row("tiles to GPU / back (GB)", lambda v: f"{v['H2D_GB']:.1f} / {v['D2H_GB']:.1f}")
    row("copies under 4 KB (scalars, status)", lambda v: f"{v['small_copies']:,}")
    row("host waits for GPU (count, s)", lambda v: f"{v['sync_n']:,}, {v['sync_s']:.2f}")

# appendix: every configuration of the report (PaRSEC.jl from the final job; the campaign's
# DPLASMA and Dagger.jl runs; the distributed job)
_fin = df.section.str.startswith(FIN)
_base = df.section.isin(["cpu", "finegrain", "gpu", "multigpu", "gemm"]) & (df.system != "PaRSEC.jl")
_dag = (df.section == "fixgpu") & (df.system == "Dagger.jl")
app = df[_fin | _base | _dag].groupby(["section", "system", "kernel", "variant", "device", "threads", "gpus", "n", "nb", "ranks"])["gflops"].agg(["median", "count"]).reset_index()
APP_ROWS = [["section", "system", "kernel", "variant", "threads", "GPUs", "ranks", "n", "nb", "GFlop/s", "runs"]]
for _, x in app.iterrows():
    APP_ROWS.append([x.section, x.system, x.kernel, x.variant or "", str(x.threads), str(x.gpus), str(x.ranks), f"{x.n:,}",
                     str(x.nb), fmt(x["median"], "", 1), str(x["count"])])
APPENDIX_TABLE = table(APP_ROWS, widths=[0.85 * inch, 1.05 * inch, 0.48 * inch, 1.05 * inch, 0.5 * inch, 0.42 * inch,
                                         0.42 * inch, 0.55 * inch, 0.38 * inch, 0.55 * inch, 0.35 * inch], keep=False)
