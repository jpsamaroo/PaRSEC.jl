# Findings: the text of sections 1 and 4-8. Executed inside results_text.py after tables.py;
# K holds the key numbers (GFlop/s, median of the runs after the first). PaRSEC.jl's numbers
# all come from the final job (series.FIN).
_ns = {stem: (nsys(stem) or {}) for stem in (latest("gpu1_nopin"), latest("gpu1_prepin"), "dpl_gpu1", "dag_gpu1")}
PNP, PPI, DP, DG = (_ns[s] for s in (latest("gpu1_nopin"), latest("gpu1_prepin"), "dpl_gpu1", "dag_gpu1"))

def x(a, b):  # ratio as "1.7×"
    if not (a == a and b == b and b): return "–"
    return f"{a / b:.0f}×" if a / b >= 10 else f"{a / b:.1f}×"
def f1(v, nd=1): return f"{v:.{nd}f}" if v == v else "–"
def _rng(v_, nd=1):
    v_ = [y for y in v_ if y == y]
    if not v_: return "–"
    lo, hi = f"{min(v_):.{nd}f}", f"{max(v_):.{nd}f}"
    return lo if lo == hi else f"{lo}–{hi}"

dpl_fact = DP.get("gpu_end_s", 0) - DP.get("factorization_start_s", 0)       # what DPLASMA's TIME(s) covers
stream_creates = next((c for n_, c, t_ in DG.get("host_api_top", []) if n_.startswith("cuStreamCreate")), 0)
reg = {(r_["system"].split(",")[0], r_["gpus"]): r_ for r_ in REG}
def reg_s(system, gpus, what="register_s"): return reg.get((system, gpus), {}).get(what, NAN)
HAVE_NUMA = bool(NUMA_TABLE)
mg8 = lambda s_: K[("mg", s_, 8)]
def _bins(stem):
    p_ = os.path.join(NS, stem + ".bins.json")
    return json.load(open(p_)) if os.path.exists(p_) else {}
BINS_PJL, BINS_DPL = _bins(latest("gpu8_prepin")), _bins("dpl_gpu8")
def _pcts(b):
    v_ = b.get("busy_pct", [])
    return ", ".join(str(x) for x in v_[:-1]) + (" and " + str(v_[-1]) if v_ else "")
DPL8 = _json("dpl_gpu8", "mgpu")
def _tot(js, key): return sum(g_[key] for g_ in js.get("gpus", [])) if js else NAN
def _each(js, key): return [g_[key] for g_ in js.get("gpus", [])] if js else []
_pageable_wins = all(K[("mg", "pageable", gp)] > K[("mg", "DPLASMA (PTG) all", gp)] for gp in (1, 2, 4, 8))
nt128 = 128

# ─── 1 Summary ───────────────────────────────────────────────────────────────
SUMMARY_POINTS = [
    f"<b>One GPU: on par with DPLASMA.</b> With the matrix page-locked before the run, as DPLASMA's reported "
    f"time assumes, PaRSEC.jl factorizes at {tf(K[('gpu', 'pinned', 40960)])} TFlop/s on one A100 (n = 40,960), "
    f"against DPLASMA's {tf(K[('gpu', 'DPLASMA (PTG)', 40960)])}. End to end, with host memory left pageable (the "
    f"default), it reaches {tf(K[('gpu', 'pageable', 40960)])} TFlop/s, against "
    f"{tf(K[('gpu', 'DPLASMA (PTG) all', 40960)])} for DPLASMA's whole run.",
    f"<b>Several GPUs: PaRSEC.jl scales like DPLASMA.</b> With the matrix pinned beforehand, its Cholesky goes "
    f"from {tf(K[('mg', 'pinned', 1)])} to {tf(mg8('pinned'))} TFlop/s on 1 to 8 GPUs, "
    f"{pct(mg8('pinned'), mg8('DPLASMA (PTG)'))} of DPLASMA's factorization rate on eight "
    f"({pct(K[('mg92', 'pinned')], K[('mg92', 'DPLASMA (PTG)')])} with n = 92,160). GEMM goes from "
    f"{tf(K[('gemm', 'pinned', 1)])} to {tf(K[('gemm', 'pinned', 8)])} TFlop/s, against DPLASMA's "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 1)])} to {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}. End to end on eight GPUs, "
    f"PaRSEC.jl's Cholesky reaches {tf(mg8('pageable'))} TFlop/s, {x(mg8('pageable'), mg8('DPLASMA (PTG) all'))} "
    f"DPLASMA's whole run, which spends most of its time page-locking the matrix.",
    f"<b>What the GPU results rest on.</b> Host memory stays pageable unless the program page-locks it with "
    f"<font face='Courier'>PaRSEC.pin</font>: registering memory holds up every GPU of the process and costs "
    f"more with every GPU ({f1(pin_ms(1))} ms per 32 MB tile with one GPU, {f1(pin_ms(8))} ms with eight). The "
    f"application places the tasks on GPUs (<font face='Courier'>PaRSEC.prefer_gpu!</font>, here with DPLASMA's "
    f"2D-cyclic map), gives DPLASMA's priorities, and writes each tile back after its last write "
    f"(<font face='Courier'>INOUT(x; writeback = true)</font>). Section 5 shows each of these in the traces.",
    f"<b>Small tasks: close to DPLASMA's DTD version.</b> DTD inserts tasks through the same PaRSEC interface "
    f"from C. With the tiles first written by PaRSEC's workers (<font face='Courier'>PaRSEC.copy_tiles</font>), "
    f"PaRSEC.jl reaches {pct(K[('fg', 'PaRSEC.jl numa', 256)], K[('fg', 'DPLASMA (DTD)', 256)])} of DTD's speed "
    f"with 45,760 tasks and {pct(K[('fg', 'PaRSEC.jl numa', 128)], K[('fg', 'DPLASMA (DTD)', 128)])} with "
    f"357,760. A task costs the inserting Julia thread {f1(jl('us'), 2)} µs, "
    f"{f1(100 * INS_C_SHARE, 0)}% of it inside PaRSEC's own insert function.",
    f"<b>CPU: on par up to 32 cores; beyond that, where the tiles live matters.</b> PaRSEC.jl reaches "
    f"{pct(K[('cpu', 'PaRSEC.jl', 8)], K[('cpu', 'DPLASMA (PTG)', 8)])} of DPLASMA's speed on 8 cores, "
    f"{pct(K[('cpu', 'PaRSEC.jl', 32)], K[('cpu', 'DPLASMA (PTG)', 32)])} on 32, and "
    f"{pct(K[('cpu', 'PaRSEC.jl', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} and "
    f"{pct(K[('cpu', 'PaRSEC.jl', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 64 and 128 with tiles written by "
    f"Julia. With the tiles written by PaRSEC's workers it reaches "
    f"{pct(K[('numa', 'numa', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} on 64 cores and "
    f"{pct(K[('numa', 'numa', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 128 (section 5.1).",
]

CPU_TEXT = (
    f"All four systems run the same MKL kernels: on one core they reach {_rng(ONE_CORE)} GFlop/s (Table 5). With "
    f"tiles of 512, PaRSEC.jl keeps pace with DPLASMA up to 32 cores: "
    f"{pct(K[('cpu', 'PaRSEC.jl', 8)], K[('cpu', 'DPLASMA (PTG)', 8)])} of its speed on 8 and "
    f"{pct(K[('cpu', 'PaRSEC.jl', 32)], K[('cpu', 'DPLASMA (PTG)', 32)])} on 32. Beyond that it falls behind: "
    f"{pct(K[('cpu', 'PaRSEC.jl', 64)], K[('cpu', 'DPLASMA (PTG)', 64)])} on 64 cores and "
    f"{pct(K[('cpu', 'PaRSEC.jl', 128)], K[('cpu', 'DPLASMA (PTG)', 128)])} on 128. DPLASMA itself gains little "
    f"from 64 to 128 cores ({fmt(K[('cpu', 'DPLASMA (PTG)', 64)])} → {fmt(K[('cpu', 'DPLASMA (PTG)', 128)])}), so "
    f"this matrix is too small to fill 128 cores. Section 5.1 traces PaRSEC.jl's loss on many cores to where the "
    f"tiles' memory lives. Dagger.jl scales to 32 cores ({fmt(K[('cpu', 'Dagger.jl', 32)])} GFlop/s) and then "
    f"slows down: {fmt(K[('cpu', 'Dagger.jl', 64)])} on 64 cores, {fmt(K[('cpu', 'Dagger.jl', 128)])} on 128. In "
    f"the campaign it failed once on 32 cores with an internal scheduler error "
    f"(<font face='Courier'>KeyError: Thunk not found</font>); a rerun succeeded.")

_fg_rest = 100 - round(100 * K[('fg', 'PaRSEC.jl numa', 128)] / K[('fg', 'DPLASMA (DTD)', 128)]) \
    if K[('fg', 'PaRSEC.jl numa', 128)] == K[('fg', 'PaRSEC.jl numa', 128)] else NAN
FG_TEXT = (
    f"Smaller tiles mean more, shorter tasks, so the cost of each task becomes visible. DPLASMA's DTD version "
    f"inserts tasks through the same PaRSEC interface as PaRSEC.jl, but from C, so it is the reference for what "
    f"the Julia layer adds. With the tiles written by Julia threads, as everywhere else in section 4, PaRSEC.jl "
    f"reaches {fmt(K[('fg', 'PaRSEC.jl', 256)])} GFlop/s with tiles of 256 and {fmt(K[('fg', 'PaRSEC.jl', 128)])} "
    f"with tiles of 128, {x(K[('fg', 'DPLASMA (DTD)', 256)], K[('fg', 'PaRSEC.jl', 256)])} and "
    f"{x(K[('fg', 'DPLASMA (DTD)', 128)], K[('fg', 'PaRSEC.jl', 128)])} slower than DTD. Most of that is where "
    f"the tiles' memory lives, as on many cores (section 5.1): the benchmark writes the tiles from Julia threads, "
    f"so their pages sit on few of the node's eight NUMA domains, while DPLASMA generates its matrix in parallel "
    f"tasks. When PaRSEC's workers write the tiles first (one copy task per tile, which is what "
    f"<font face='Courier'>PaRSEC.copy_tiles</font> does) and Julia runs one thread, PaRSEC.jl reaches "
    f"{fmt(K[('fg', 'PaRSEC.jl numa', 256)])} GFlop/s with tiles of 256, against DTD's "
    f"{fmt(K[('fg', 'DPLASMA (DTD)', 256)])}, and {fmt(K[('fg', 'PaRSEC.jl numa', 128)])} with tiles of 128, "
    f"against {fmt(K[('fg', 'DPLASMA (DTD)', 128)])} (Figure 4, Table 6).")
INS_TEXT = (
    f"Table 7 gives the cost per task. With empty task bodies the inserting thread inserts the 357,760 tasks of "
    f"tiles of 128 in {f1(ins('empty', 128, 'insert_s'), 2)} s, and the graph is done "
    f"{f1(ins('empty', 128), 2)} s after the start, {f1(1e6 * ins('empty', 128) / 357760, 2)} µs per task. A "
    f"sampling profile of the inserting thread puts {f1(100 * INS_C_SHARE, 0)}% of its time inside PaRSEC's "
    f"insert function, which DTD calls too. The Julia side keeps each task's function and arguments in a "
    f"lock-free ring of slots indexed by task id: the inserting thread fills a slot with one compare-and-swap, "
    f"and the worker that runs the task empties it with one atomic store; a slot still in use after "
    f"16,384 more insertions sends the entry to a locked dictionary instead. Task classes are looked up with a "
    f"key of concrete type, and a task allocates {f1(jl('bytes'), 0)} bytes on the Julia side. "
    + (f"With tiles of 128 the remaining {_fg_rest:.0f}% to DTD is insertion: the run takes "
       f"{16384**3 / 3 / K[('fg', 'PaRSEC.jl numa', 128)] / 1e9:.2f} s, and inserting the tasks alone takes "
       f"{f1(ins('empty', 128, 'insert_s'), 2)} s. " if _fg_rest == _fg_rest and _fg_rest > 0 else "") +
    f"Dagger.jl is two orders of magnitude slower here: {fmt(K[('fg', 'Dagger.jl', 256)], '', 1)} GFlop/s with "
    f"tiles of 256, and {fmt(K[('fg', 'Dagger.jl', 128)], '', 1)} with 128 (one run of 812 s). DPLASMA's PTG "
    f"version drops to {fmt(K[('fg', 'DPLASMA (PTG)', 128)])} GFlop/s at tiles of 128; its taskpool setup at that "
    f"size was not investigated.")

GPU1_TEXT = (
    f"DPLASMA prints two times, and on GPUs the difference matters. Its <i>factorization</i> time (TIME(s)) starts "
    f"after the taskpool is created. Creating it reserves GPU memory and page-locks the whole matrix with "
    f"<font face='Courier'>cudaHostRegister</font>. Its <i>whole lifetime</i> includes that setup. PaRSEC.jl is "
    f"shown both ways. <b>Pageable</b> is the default: the matrix is never page-locked, and the time covers "
    f"the whole taskpool, as DPLASMA's lifetime does. <b>Pinned</b> page-locks the matrix with "
    f"<font face='Courier'>PaRSEC.pin</font> before the timer starts, as DPLASMA's factorization time assumes. "
    f"Against the lifetime, pageable PaRSEC.jl reaches "
    f"{pct(K[('gpu', 'pageable', 20480)], K[('gpu', 'DPLASMA (PTG) all', 20480)])}, "
    f"{pct(K[('gpu', 'pageable', 40960)], K[('gpu', 'DPLASMA (PTG) all', 40960)])} and "
    f"{pct(K[('gpu', 'pageable', 61440)], K[('gpu', 'DPLASMA (PTG) all', 61440)])} of DPLASMA's speed for "
    f"n = 20,480, 40,960 and 61,440. Against the factorization time, pinned PaRSEC.jl reaches "
    f"{pct(K[('gpu', 'pinned', 20480)], K[('gpu', 'DPLASMA (PTG)', 20480)])}, "
    f"{pct(K[('gpu', 'pinned', 40960)], K[('gpu', 'DPLASMA (PTG)', 40960)])} and "
    f"{pct(K[('gpu', 'pinned', 61440)], K[('gpu', 'DPLASMA (PTG)', 61440)])}. Dagger.jl reaches "
    f"{tf(K[('gpu', 'Dagger.jl', 20480)])}–{tf(K[('gpu', 'Dagger.jl', 61440)])} TFlop/s with CUDA.jl's BLAS "
    f"wrappers, and {tf(dag_lean)} at n = 40,960 with PaRSEC.jl's kernels.")
GPU1_CAPTION = (
    "<b>Figure 5.</b> Cholesky on one A100-SXM4-80GB, tiles of 2,048, TFlop/s (median of runs 2 and 3; bars "
    "span all runs). Hatched: DPLASMA's whole taskpool lifetime, the span the pageable PaRSEC.jl time also "
    "covers. Pinned PaRSEC.jl compares with DPLASMA's factorization time.")

MG_TEXT = (
    f"With the matrix pinned beforehand, PaRSEC.jl reaches {tf(K[('mg', 'pinned', 1)])}, "
    f"{tf(K[('mg', 'pinned', 2)])}, {tf(K[('mg', 'pinned', 4)])} and {tf(mg8('pinned'))} TFlop/s on 1, 2, 4 and "
    f"8 GPUs (Figure 6, Table 9). That is {pct(K[('mg', 'pinned', 2)], K[('mg', 'DPLASMA (PTG)', 2)])}, "
    f"{pct(K[('mg', 'pinned', 4)], K[('mg', 'DPLASMA (PTG)', 4)])} and "
    f"{pct(mg8('pinned'), mg8('DPLASMA (PTG)'))} of DPLASMA's factorization rate on 2, 4 and 8 GPUs. With "
    f"n = 92,160 on eight GPUs it reaches {tf(K[('mg92', 'pinned')])}, against {tf(K[('mg92', 'DPLASMA (PTG)')])}. "
    f"End to end with pageable memory, PaRSEC.jl reaches {tf(K[('mg', 'pageable', 2)])}, "
    f"{tf(K[('mg', 'pageable', 4)])} and {tf(mg8('pageable'))} TFlop/s on 2, 4 and 8 GPUs. DPLASMA's whole "
    f"lifetime does not scale ({tf(K[('mg', 'DPLASMA (PTG) all', 1)])} → {tf(mg8('DPLASMA (PTG) all'))}), "
    f"because page-locking the 30 GB matrix for eight GPUs takes {reg_s('DPLASMA', 8):.1f} s (section 5.3). For "
    f"GEMM, pinned PaRSEC.jl reaches {tf(K[('gemm', 'pinned', 1)])}, {tf(K[('gemm', 'pinned', 2)])}, "
    f"{tf(K[('gemm', 'pinned', 4)])} and {tf(K[('gemm', 'pinned', 8)])} TFlop/s, against DPLASMA's "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 1)])}, {tf(K[('gemm', 'DPLASMA (PTG)', 2)])}, "
    f"{tf(K[('gemm', 'DPLASMA (PTG)', 4)])} and {tf(K[('gemm', 'DPLASMA (PTG)', 8)])}, with each GPU starting its "
    f"updates at a different step (section 5.3). Dagger.jl, with CUDA.jl's wrappers and its default round-robin "
    f"placement, reaches {tf(K[('mg', 'Dagger.jl', 8)])} TFlop/s for Cholesky and "
    f"{tf(K[('gemm', 'Dagger.jl', 8)])} for GEMM on eight GPUs.")
MG_CAPTION = (
    "<b>Figure 6.</b> Several A100s (log scale; median of runs 2 and 3, bars span all runs). (a) Cholesky, "
    "n = 61,440 (465 tiles of 2,048); (b) GEMM C += A·B, n = 32,768. PaRSEC.jl end to end with pageable memory "
    "and with the matrix pinned beforehand; DPLASMA with its factorization time and its whole lifetime; "
    "Dagger.jl with CUDA.jl's wrappers.")

# ─── 5 Profiling ─────────────────────────────────────────────────────────────
PROF_INTRO = (
    "Three tools were used. PaRSEC.jl's own task profiler (<font face='Courier'>PaRSEC.profile</font>) gives "
    "the time spent in each kind of task body. Nsight Systems traces GPU kernels, copies and the host's CUDA "
    "calls; the last run of a configuration is traced, after the warm-up runs. Variant runs switch one choice "
    "at a time. PaRSEC.jl's runs come from the same job as its numbers in section 4; DPLASMA's and Dagger.jl's "
    "traces come from the campaign.")

_bi = lambda v_, t: K[("numa", v_, t)]
CPU_PROF_TEXT = (
    (f"On 64 cores (Figure 8), PaRSEC.jl's workers spend {CPROF_BODY:.1f}% of their time in task bodies, i.e. in "
     f"BLAS. The other {100 - CPROF_BODY:.1f}% is the runtime, waiting for dependencies and the end of the graph, "
     f"where fewer tasks are ready than cores. Inside the bodies, a gemm on a 512 tile takes {CPROF_GEMM_MS:.1f} ms. "
     f"At the one-core rate of Table 5 ({fmt(K[('cpu', 'PaRSEC.jl', 1)], '', 1)} GFlop/s) it would take "
     f"{2 * 512**3 / K[('cpu', 'PaRSEC.jl', 1)] / 1e6:.1f} ms. With 64 cores busy, each core gets less memory "
     f"bandwidth and cache, which slows every system: DPLASMA averages "
     f"{K[('cpu', 'DPLASMA (PTG)', 64)] / 64:.1f} GFlop/s per core at 64 cores. " if CPROF else "")
    + ("Where the tiles' memory lives explains most of the rest (Table 11). The node has 8 NUMA domains. A page is "
       "placed on the domain of the thread that first writes it, and the benchmark's tiles are first written by "
       "Julia threads. If PaRSEC's workers write the tiles first instead (the copy of the matrix runs as PaRSEC "
       f"tasks), PaRSEC.jl reaches {fmt(_bi('numa', 64))} GFlop/s on 64 cores, "
       f"{pct(_bi('numa', 64), K[('cpu', 'DPLASMA (PTG)', 64)])} of DPLASMA's speed, against "
       f"{fmt(_bi('', 64))} with the tiles written by Julia. On 128 cores it reaches {fmt(_bi('numa', 128))} "
       f"GFlop/s, {pct(_bi('numa', 128), K[('cpu', 'DPLASMA (PTG)', 128)])} of DPLASMA's speed, against "
       f"{fmt(_bi('', 128))}. Running Julia with one thread instead of 16 next to PaRSEC's workers gives "
       f"{fmt(_bi('numa+jt1', 64))} and {fmt(_bi('numa+jt1', 128))} GFlop/s on 64 and 128 cores with the tiles "
       f"written by PaRSEC's workers, and {fmt(_bi('jt1', 64))} and {fmt(_bi('jt1', 128))} with the tiles written "
       f"by Julia. Both are choices of the application: "
       "<font face='Courier'>PaRSEC.copy_tiles</font> and <font face='Courier'>PaRSEC.zeros_tiles</font> make "
       "tiles that PaRSEC's workers write first."
       if HAVE_NUMA else ""))
CPU_PROF_CAPTION = (
    "<b>Figure 8.</b> PaRSEC.jl on 64 CPU threads, n = 16,384, tiles of 512 (first run). (a) Time in task "
    "bodies per kind of task, summed over threads. (b) Share of all thread time spent in bodies.")
NUMA_CAPTION = ("PaRSEC.jl on 64 and 128 threads, GFlop/s (median of runs 2 and 3): which threads first write "
                "the tiles (Julia's or PaRSEC's workers), and how many Julia threads run next to PaRSEC's workers.")

GPU_PROF_TEXT = (
    f"Figure 9 shows one traced Cholesky on one A100 (n = 40,960, 210 tiles of 32 MB, 1,540 tasks) per system, "
    f"and Figure 10 and Table 12 break the time down. PaRSEC.jl makes no page-locking calls during the run, and "
    + ("the thread that drives its GPU never waits for it" if PNP.get('sync_n', 0) == 0 and PPI.get('sync_n', 0) == 0 else
       f"the thread that drives its GPU waits for it {PNP.get('sync_n', 0):,} times") + f". With pageable "
    f"memory the run takes {PNP.get('window_s', NAN):.2f} s and the GPU computes "
    f"{100 * PNP.get('kernel_busy_s', 0) / max(PNP.get('window_s', 1), 1e-9):.0f}% of the time; with the matrix "
    f"pinned beforehand it takes {PPI.get('window_s', NAN):.2f} s, and the GPU computes "
    f"{100 * PPI.get('kernel_busy_s', 0) / max(PPI.get('window_s', 1), 1e-9):.0f}% of the time. DPLASMA's "
    f"factorization takes {dpl_fact:.2f} s, after {DP.get('pin_s', 0):.2f} s of page-locking and unlocking that "
    f"its reported time leaves out. PaRSEC.jl copies {PPI.get('H2D_GB', 0):.1f} GB to the GPU and "
    f"{PPI.get('D2H_GB', 0):.1f} GB back, DPLASMA {DP.get('H2D_GB', 0):.1f} and {DP.get('D2H_GB', 0):.1f}: each "
    f"tile of the lower triangle (13.4 GB) once in each direction. Dagger.jl copies {DG.get('H2D_GB', 0):.1f} GB "
    f"to the GPU, every tile twice. It writes results back in a burst at the end, and its GPU computes "
    f"{100 * DG.get('kernel_busy_s', 0) / max(DG.get('window_s', 1), 1e-9):.0f}% of the time. On the host it "
    f"creates a CUDA stream per task ({stream_creates:,} calls).")
GPU_TL_CAPTION = (
    "<b>Figure 9.</b> One Cholesky on one A100 (n = 40,960, tiles of 2,048), traced with Nsight Systems, from "
    "the start of the timed run. Lanes: GPU kernels; host-to-GPU and GPU-to-host tile copies (8-byte scalar "
    "copies omitted); the host's page-locking calls; host calls that wait for the GPU.")
GPU_ACT_CAPTION = (
    "<b>Figure 10.</b> The same runs split by what the GPU does: computing (any kernel running), only copying, idle "
    "while the host page-locks or unlocks memory, idle otherwise.")

_p8 = PIN.get(8, {})
MG_PROF_TEXT = (
    f"Page-locking memory for the GPUs gets slower with every GPU in the process (Table 13): the driver maps each "
    f"registered page for every device. <font face='Courier'>PaRSEC.pin</font>, which registers one tile per "
    f"call, took {f1(pin_ms(1))} ms per 32 MB tile with one GPU, {f1(pin_ms(2))} with two, {f1(pin_ms(4))} with "
    f"four and {f1(pin_ms(8))} with eight: {f1(_p8.get('pin_s', NAN), 2)} s for the 465 tiles of n = 61,440 on "
    f"eight GPUs, plus {f1(_p8.get('unpin_s', NAN), 2)} s to unlock them. While a registration runs, the other "
    f"threads' CUDA calls wait, so no GPU gets new work. DPLASMA registers the matrix with a few large calls, "
    f"which are faster per byte, but still needs {reg_s('DPLASMA', 8):.1f} s for eight GPUs, against a "
    f"factorization of about one second (Figure 11). Copies from pageable memory avoid all of this: each GPU's "
    f"driving thread makes its own copies through the driver's staging buffers. That is why PaRSEC.jl leaves host "
    f"memory pageable unless the program calls <font face='Courier'>PaRSEC.pin</font>"
    + (", and why pageable PaRSEC.jl is faster end to end than DPLASMA's whole lifetime on 1 to 8 GPUs "
       "(section 4.4). " if _pageable_wins else ". ") +
    f"Where tasks run is the second half of the picture. PaRSEC sends a GPU task to the device that holds the "
    f"newest copy of the data it writes, and otherwise to the least loaded one. The benchmark gives DPLASMA's "
    f"2D-cyclic map through <font face='Courier'>PaRSEC.prefer_gpu!</font>, so every GPU gets the same share: in "
    f"the pinned trace on eight GPUs each GPU computes for {_rng([v_ for v_ in _each(MG8, 'busy_s')], 2)} s, and "
    f"together they copy {_tot(MG8, 'H2D_n'):,.0f} tiles in, {_tot(MG8, 'D2H_n'):,.0f} back and "
    f"{_tot(MG8, 'P2P_n'):,.0f} between GPUs ({_tot(MG8, 'P2P_GB'):.1f} GB); DPLASMA copies "
    f"{_tot(DPL8, 'H2D_n'):,.0f}, {_tot(DPL8, 'D2H_n'):,.0f} and {_tot(DPL8, 'P2P_n'):,.0f} "
    f"({_tot(DPL8, 'P2P_GB'):.1f} GB). Each tile goes back to the host right after its last write "
    f"(<font face='Courier'>INOUT(x; writeback = true)</font>), as in DPLASMA, so the copies back spread over the "
    f"run instead of starting together when the taskpool waits; CUDA.jl's cuBLAS and cuSOLVER handles are kept "
    f"per PaRSEC stream, so a worker thread does not need its own set for every GPU. The GPUs' use over time "
    f"follows DPLASMA's: {_pcts(BINS_PJL)}% in successive 100 ms windows, against DPLASMA's {_pcts(BINS_DPL)}%, "
    f"and the factorization takes {BINS_PJL.get('factorization_s', NAN):.2f} s on eight GPUs, against DPLASMA's "
    f"{BINS_DPL.get('factorization_s', NAN):.2f} s.")
GPU8_CAPTION = (
    "<b>Figure 11.</b> Cholesky on eight A100s (n = 61,440): kernels per GPU and the host's page-locking calls, "
    "from the start of the timed run. Each panel has its own time axis.")

GEMM_TEXT = (
    "GEMM depends on the order in which the updates are inserted. With DPLASMA's 2D-cyclic map each tile of A is "
    "read by two GPUs and each tile of B by four. In the plain order (all of C updated with k = 1, then k = 2, "
    "and so on) all GPUs ask for the same tiles at the same time, and each fetches them from the host over PCIe "
    "links that pairs of GPUs share. The benchmark starts each GPU's updates at a different k (GPU g starts at "
    "k = g·nt/8 and wraps around): the first GPU that needs a tile fetches it from the host, and the others find "
    "it on a peer and copy it over NVLink. In the pinned trace on eight GPUs each GPU pulls "
    f"{_rng(_each(GM8, 'H2D_GB'))} GB from the host and {_rng(_each(GM8, 'P2P_GB'))} GB from its peers, computes "
    f"for {_rng(_each(GM8, 'busy_s'), 2)} s and only copies for {_rng(_each(GM8, 'copy_only_s'), 2)} s; DPLASMA's "
    f"GPUs each pull {_rng(_each(GM8D, 'H2D_GB'))} GB from the host, compute for {_rng(_each(GM8D, 'busy_s'), 2)} s "
    f"and only copy for {_rng(_each(GM8D, 'copy_only_s'), 2)} s. DPLASMA's GPU GEMM is a separate algorithm, which "
    f"paces these transfers "
    "with barrier tasks. The order of the updates of a tile only changes the result by rounding.")

# ─── several nodes (run_dist.sh: <FIN>dist_pingpong, _check, _scaling) ──────
_dsc = df[df.section == FIN + "dist_scaling"] if "ranks" in df else df.iloc[:0]
HAVE_DIST = len(_dsc) > 0
DNODES = sorted(int(r) for r in _dsc.ranks.unique()) if HAVE_DIST else []
def dg(system, r):
    return med(_dsc[(_dsc.system == system) & (_dsc.ranks == r)])
_pp = [_kv(l) for l in _log(FIN + "dist_pingpong") if l.startswith("PINGPONG ")]
def _ppv(nbytes, key):
    v_ = [float(d["one_way_us" if key == "us" else key]) for d in _pp if int(d["bytes"]) == nbytes]
    return float(np.median(v_)) if v_ else NAN
_cpu = {l.split(":", 1)[0][6:].strip(): l.split(":", 1)[1].strip() for l in _log(FIN + "dist_pingpong") if l.startswith("LSCPU ")}
_chk = [_kv(l) for l in _log(FIN + "dist_check") if l.startswith("BENCH ")]
_dchk = [l for l in _log(FIN + "dist_check") if "CORRECT" in l]
DIST_ROWS = [["nodes", "PaRSEC.jl", "DPLASMA (PTG)", "DPLASMA (DTD)", "PaRSEC.jl / PTG", "PaRSEC.jl / DTD"]]
for r_ in DNODES:
    a_, p_, d_ = dg("PaRSEC.jl", r_), dg("DPLASMA (PTG)", r_), dg("DPLASMA (DTD)", r_)
    DIST_ROWS.append([str(r_), fmt(a_), fmt(p_), fmt(d_), pct(a_, p_), pct(a_, d_)])
def _sci(v_): m_, e_ = f"{v_:.1e}".split("e"); return f"{m_}·10<super>{int(e_)}</super>".replace("-", "−")
if HAVE_DIST:
    _n = int(_dsc.n.iloc[0]); _nb = int(_dsc.nb.iloc[0]); _t = int(_dsc.threads.iloc[0]); _R = max(DNODES)
    _cores = (int(_cpu.get("Core(s) per socket", "0")) * int(_cpu.get("Socket(s)", "0"))) if _cpu else 0
    _eff = lambda s_: 100 * dg(s_, _R) / (_R * dg(s_, 1)) if dg(s_, 1) == dg(s_, 1) else NAN
    _ipr = {}
    for l in _log(FIN + "distib_scaling"):     # the same runs with libfabric's TCP provider on the IPoIB interface
        if l.startswith("BENCH "):
            kv = _kv(l)
            if int(kv["rep"]) > 1: _ipr.setdefault(("PaRSEC.jl", int(kv["ranks"])), []).append(float(kv["gflops"]))
        elif l.startswith("DPLASMA ") and "TIME(s)" in l:
            m_ = re.search(r"bin=(\S+) ranks=(\d+).*?:\s+([\d.]+) gflops", l)
            if m_: _ipr.setdefault(("DPLASMA (DTD)" if m_.group(1).endswith("_dtd") else "DPLASMA (PTG)",
                                    int(m_.group(2))), []).append(float(m_.group(3)))
    _ipd = max([abs(np.median(v_) / dg(k_[0], k_[1]) - 1) for k_, v_ in _ipr.items() if dg(k_[0], k_[1]) == dg(k_[0], k_[1])] or [NAN])
    _smt = int(_cpu.get("Thread(s) per core", "1")) if _cpu else 1
    _nt = _n // _nb
    _lat = sorted(float(d["one_way_us"]) for d in _pp if int(d["bytes"]) == 8)
    DIST_TEXT = (
        f"With several MPI ranks, tiles live in a <font face='Courier'>PaRSEC.TileCollection</font> whose owner "
        f"function maps each tile to a rank, and every rank inserts the whole task graph: PaRSEC runs each task on "
        f"the rank that owns the tile it writes and sends it the tiles it reads. The benchmark "
        f"(<font face='Courier'>dist_cholesky.jl</font>) uses DPLASMA's block-cyclic map over a P × 1 grid of "
        f"ranks and DPLASMA's priorities, and generates the matrix in tasks on the owners of the tiles. It ran on "
        f"up to {_R} nodes of another partition, each with one {_cpu.get('Model name', 'AMD EPYC')} ({_cores} cores, "
        f"{_smt * _cores} hardware threads) and 64 GB, one rank per node with {_t} worker threads, n = {_n:,} and "
        f"tiles of {_nb}; DPLASMA's PTG and DTD versions ran in the same job with the same settings. All three use "
        f"the same MPI library, MPICH from MPICH_jll 5.0.3 (as in Table 3), which PaRSEC_jll links to. Its built-in "
        f"libfabric has only TCP transports, so messages go over TCP rather than over the nodes' InfiniBand: MPI.jl "
        f"measured {_rng(_lat, 0)} µs one way for 8 bytes and {_ppv(32 << 20, 'GB_per_s'):.1f} GB/s for 32 MB "
        f"between two nodes"
        + (f". Running the same experiment with the TCP transport on the IPoIB interface changed no result by more "
           f"than {100 * _ipd:.0f}%" if _ipr and _ipd == _ipd else "") +
        f". PaRSEC.jl reached {fmt(dg('PaRSEC.jl', 1))} GFlop/s on one node and {fmt(dg('PaRSEC.jl', _R))} on {_R} "
        f"({_eff('PaRSEC.jl'):.0f}% parallel efficiency), against {fmt(dg('DPLASMA (PTG)', _R))} for DPLASMA's PTG "
        f"version ({_eff('DPLASMA (PTG)'):.0f}%) and {fmt(dg('DPLASMA (DTD)', _R))} for its DTD version "
        f"({_eff('DPLASMA (DTD)'):.0f}%) (Figure 7, Table 10). With tiles of {_nb} a task runs for milliseconds, so "
        f"what the Julia layer adds per task does not show, as on one node with large tiles; every rank inserting "
        f"all {_nt + _nt * (_nt - 1) + (_nt - 2) * (_nt - 1) * _nt // 6:,} tasks, including those it does not run, "
        f"did not slow it down at this scale. "
        f"DPLASMA's DTD tester reports one run per configuration; the other numbers are medians of runs 2 and 3.")
    DIST_SUMMARY = (
        f"Distributed over {_R} CPU nodes with MPI, PaRSEC.jl ran the factorization at "
        f"{pct(dg('PaRSEC.jl', _R), dg('DPLASMA (PTG)', _R))} of the speed of DPLASMA's PTG version and "
        f"{pct(dg('PaRSEC.jl', _R), dg('DPLASMA (DTD)', _R))} of its DTD version (section 4.5). ")
    _res = [float(d["check"]) for d in _chk if d.get("check", "NaN") not in ("NaN", "nan")]
    DIST_CHECK = (
        (f"Correctness: PaRSEC.jl's factor, gathered on rank 0, gave ||A − L L<super>T</super>|| / ||A|| = "
         + (_sci(_res[0]) if min(_res) == max(_res) else f"{_sci(min(_res))} to {_sci(max(_res))}") +
         f" on 1 and {_R} ranks (n = 6,144, tiles of 256)") if _res else
        "Correctness: the residual check did not run") + (
        f"; DPLASMA's own checks reported {', '.join(sorted(set('INCORRECT' if 'INCORRECT' in l else 'CORRECT' for l in _dchk)))}."
        if _dchk else ".")
    SUMMARY_POINTS.append(
        f"<b>Several nodes: on par with DPLASMA.</b> Distributed over {_R} CPU nodes with MPI (one rank per node, "
        f"tiles in a <font face='Courier'>TileCollection</font>), PaRSEC.jl's Cholesky ran at "
        f"{fmt(dg('PaRSEC.jl', _R))} GFlop/s, against {fmt(dg('DPLASMA (PTG)', _R))} for DPLASMA's PTG version and "
        f"{fmt(dg('DPLASMA (DTD)', _R))} for its DTD version, with {_eff('PaRSEC.jl'):.0f}% parallel efficiency "
        f"(section 4.5).")

# ─── 6 Correctness ───────────────────────────────────────────────────────────
_raw = pd.read_csv(os.path.join(RES, "results.csv"))
_chkv = pd.to_numeric(_raw[(_raw.system == "PaRSEC.jl") & _raw.section.str.startswith(FIN)]["check"], errors="coerce").dropna()
_chkv = _chkv[_chkv > 0]
_TS = {"pass": 0, "total": 0, "bad": 0, "n": 0}
_tl = open(os.path.join(RES, FIN + "test.full.log"), errors="replace").read().splitlines() \
    if os.path.exists(os.path.join(RES, FIN + "test.full.log")) else []
for i_, l in enumerate(_tl):
    if l.startswith("Test Summary:") and i_ + 1 < len(_tl):
        cols = [c_.strip() for c_ in l.split("|")[1].split()]
        vals = _tl[i_ + 1].split("|")[1].split() if "|" in _tl[i_ + 1] else []
        d_ = dict(zip(cols, vals))
        _TS["n"] += 1; _TS["pass"] += int(d_.get("Pass", 0)); _TS["total"] += int(d_.get("Total", 0))
        _TS["bad"] += int(d_.get("Fail", 0)) + int(d_.get("Error", 0))
_texit = next((l for l in _log(FIN + "test") if l.startswith("exit ")), "")
CORRECT_TEXT = (
    "Every PaRSEC.jl configuration checked its first run by solving A x = b with the computed factor or product, "
    "on CPUs and on 1 to 8 GPUs"
    + (f"; the relative residuals are between {_sci(_chkv.min())} and {_sci(_chkv.max())}" if len(_chkv) else "") +
    ". DPLASMA's own checks passed for Cholesky on CPU, one GPU and eight GPUs. "
    + (f"The test suite (<font face='Courier'>test/</font>: CPU, MPI with 1–4 ranks, GPU on all eight devices) "
       f"ran in the same job as the measurements: {_TS['pass']:,} of {_TS['total']:,} tests passed in "
       f"{_TS['n']} test sets{', none failed' if _TS['bad'] == 0 and _TS['pass'] == _TS['total'] else ''}. "
       if _TS["n"] else "") +
    "With several GPUs, PaRSEC master can give a task a stale copy of a tile that another GPU wrote "
    "(ICLDisco/parsec#878, fix drafted in QingleiCao/parsec#36). Without the fix, on master at 3bc02c28f, 6 of the "
    "55 GPU tests fail on eight GPUs, all in the test set that runs random task graphs across the GPUs. "
    "PaRSEC.jl's multi-GPU runs here use PaRSEC master with that fix; DPLASMA's use the same master without it. "
    "PaRSEC.jl uses one GPU by default.")
SUMMARY_POINTS.append(
    "<b>Correct everywhere.</b> Every PaRSEC.jl configuration passed a residual check"
    + (f" (≤ {_sci(_chkv.max())})" if len(_chkv) else "") + ", on CPUs, on 1 to 8 GPUs"
    + (" and on several nodes" if HAVE_DIST else "")
    + (", and the test suite passes on the final code" if _TS["n"] and _TS["bad"] == 0 and _TS["pass"] == _TS["total"] else "")
    + ".")

LIMITS = [
    ("One node (2 × 64-core AMD EPYC 7742, 8 NUMA domains, 8 A100-SXM4-80GB) for everything but section 4.5, "
     "whose distributed runs cover three CPU nodes, one problem size and one rank per node, with MPI over TCP; "
     "distributed GPU runs were not possible here (the multi-node partition has AMD GPUs, which PaRSEC.jl does "
     "not support)." if HAVE_DIST else
     "One node (2 × 64-core AMD EPYC 7742, 8 NUMA domains, 8 A100-SXM4-80GB)."),
    "PaRSEC.jl's numbers come from one job on the final code; DPLASMA's and Dagger.jl's on one node come from "
    "the campaign a day earlier, on the same node with the same libraries. Two runs per configuration count (the "
    "first is dropped); the bars in the figures span all runs.",
    "Placing tiles on NUMA domains is left to the application (README, <font face='Courier'>PaRSEC.copy_tiles</font>); "
    "the benchmark's default runs write the tiles from Julia, as most applications would. "
    + (f"With 357,760 tasks, inserting from one Julia thread limits PaRSEC.jl to "
       f"{pct(K[('fg', 'PaRSEC.jl numa', 128)], K[('fg', 'DPLASMA (DTD)', 128)])} of DTD's speed."
       if K[('fg', 'PaRSEC.jl numa', 128)] == K[('fg', 'PaRSEC.jl numa', 128)] else ""),
    "DPLASMA calls MKL, cuBLAS and cuSOLVER through its own C task bodies; the Julia systems share one set of "
    f"Julia kernels over the same libraries. Dagger.jl's GPU numbers use CUDA.jl's wrappers; with PaRSEC.jl's "
    f"kernels it reached {tf(dag_lean)} TFlop/s on one GPU (n = 40,960), against {tf(K[('gpu', 'Dagger.jl', 40960)])}.",
    "Dagger.jl was run with its default round-robin scheduler. Its cost-model schedulers failed with a "
    "<font face='Courier'>MethodError</font> in this version (0.18).",
]

NEXT_STEPS = [
    "<b>Page-locking inside a taskpool.</b> <font face='Courier'>PaRSEC.pin</font> covers arrays the program "
    "keeps. Arrays of a single taskpool could be registered with one call per contiguous allocation, which is "
    "faster per byte than one call per tile (Table 13).",
    "<b>Per-task cost.</b> Most of the inserting thread's time per task is in PaRSEC's insert function itself, "
    "which DTD pays too. Inserting from several threads, which PaRSEC DTD does not allow in one taskpool, would "
    "be the next step for graphs of millions of small tasks.",
    "<b>Fast networks.</b> MPI goes over TCP in section 4.5 because the libfabric inside MPICH_jll has no "
    "InfiniBand transport. PaRSEC_jll has builds for the MPICH, Open MPI and standard MPI ABIs, and MPIPreferences "
    "selects the one that matches the system's MPI; this was not tried here. MPItrampoline cannot be used, because "
    "PaRSEC needs MPI constants at compile time. The distributed runs should then be repeated at larger scale.",
    "<b>Distributed GPUs.</b> Tiles of a <font face='Courier'>TileCollection</font> cannot be used by GPU "
    "tasks yet; this, and runs on a multi-node system with NVIDIA GPUs, is the main missing piece for "
    "distributed GPU work.",
    "<b>Upstream.</b> The multi-GPU fix (QingleiCao/parsec#36, for ICLDisco/parsec#878) has to reach PaRSEC before "
    "PaRSEC.jl can use several GPUs by default. jpsamaroo/Yggdrasil#2 moves the PaRSEC_jll recipe of "
    "Yggdrasil#13642 to PaRSEC master at 3bc02c28f, packaged as 4.1.0: it builds for all 80 platforms other than "
    "macOS, and PaRSEC.jl's test suite passes with it on x86_64 Linux, on CPUs and on one GPU. It still has to be "
    "merged and the package registered before PaRSEC.jl can be installed from the registry, and the recipe will "
    "move to the next PaRSEC release once there is one.",
]
