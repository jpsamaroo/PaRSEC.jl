# Executed by build_report.py with df, sel, med, fmt, tf, nsys, story and the pdfkit names in scope.
# Every PaRSEC.jl number comes from the final job (sections <FIN>*, series.py); DPLASMA and
# Dagger.jl come from the campaign's sections (cpu, finegrain, gpu, multigpu, gemm) and, for
# several nodes, from the final distributed job (<FIN>dist_*).
from setup_text import setup_section, reproduce_section
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from series import pick, LABEL, latest, FIN

def g(section, system, variant="", **kw):
    return med(sel(section, system, variant, **kw))

def core_gflops(section, **kw):        # DPLASMA PTG factorisation-only GFlop/s
    d = sel(section, "DPLASMA (PTG)", **kw)
    if not len(d): return float("nan")
    flops = d.n.iloc[0] ** 3 / 3 if d.kernel.iloc[0] == "potrf" else 2.0 * d.n.iloc[0] ** 3
    return (flops / d.seconds_core.astype(float) / 1e9).median()

def pct(a, b): return fmt(100 * a / b, "%") if a == a and b == b and b else "–"
def _kv(line): return dict(re.findall(r"(\w+)=(\S+)", line))
def _log(name):
    p_ = os.path.join(RES, name + ".log")
    return [l.rstrip("\n") for l in open(p_, errors="replace")] if os.path.exists(p_) else []
def _median(v_): return float(np.median(v_)) if v_ else float("nan")
def _json(stem, ext):
    p_ = os.path.join(NS, f"{stem}.{ext}.json")
    return json.load(open(p_)) if os.path.exists(p_) else {}
NAN = float("nan")

# ─── key numbers (GFlop/s, median of runs 2 and 3) ───────────────────────────
K = {}
BASE = ("DPLASMA (PTG)", "DPLASMA (DTD)", "Dagger.jl")
for t in (1, 8, 32, 64, 128):
    K[("cpu", "PaRSEC.jl", t)] = g(FIN + "cpu", "PaRSEC.jl", threads=t)
    for s in BASE:
        K[("cpu", s, t)] = g("cpu", s, threads=t)
for nb in (1024, 256, 128):
    K[("fg", "PaRSEC.jl", nb)] = g(FIN + "finegrain", "PaRSEC.jl", nb=nb)
    for s in BASE:
        K[("fg", s, nb)] = g("finegrain", s, nb=nb)
for s in ("PaRSEC.jl",) + BASE:
    K[("fg", s, 512)] = K[("cpu", s, 64)]
# who first writes the tiles (variant numa: PaRSEC's workers) and how many Julia threads run
# next to PaRSEC's workers (jt1: one instead of 16); tiles of 512 (FINnuma) and smaller (FINfgnuma)
for t in (64, 128):
    for v_ in ("", "numa", "jt1", "numa+jt1"):
        K[("numa", v_, t)] = g(FIN + "numa", "PaRSEC.jl", v_, threads=t)
for nb in (1024, 256, 128):
    K[("fg", "PaRSEC.jl numa", nb)] = g(FIN + "fgnuma", "PaRSEC.jl", "numa+jt1", nb=nb)
K[("fg", "PaRSEC.jl numa", 512)] = K[("numa", "numa+jt1", 64)]
for n in (20480, 40960, 61440):
    K[("gpu", "Dagger.jl", n)] = g("gpu", "Dagger.jl", n=n)
    K[("gpu", "DPLASMA (PTG)", n)] = core_gflops("gpu", n=n)
    K[("gpu", "DPLASMA (PTG) all", n)] = g("gpu", "DPLASMA (PTG)", n=n)
for gp in (1, 2, 4, 8):
    K[("mg", "Dagger.jl", gp)] = g("multigpu", "Dagger.jl", n=61440, gpus=gp)
    K[("mg", "DPLASMA (PTG)", gp)] = core_gflops("multigpu", n=61440, gpus=gp)
    K[("mg", "DPLASMA (PTG) all", gp)] = g("multigpu", "DPLASMA (PTG)", n=61440, gpus=gp)
    K[("gemm", "Dagger.jl", gp)] = g("gemm", "Dagger.jl", gpus=gp)
    K[("gemm", "DPLASMA (PTG)", gp)] = core_gflops("gemm", gpus=gp)
    K[("gemm", "DPLASMA (PTG) all", gp)] = g("gemm", "DPLASMA (PTG)", gpus=gp)
K[("mg92", "DPLASMA (PTG)")] = core_gflops("multigpu", n=92160, gpus=8)
K[("mg92", "DPLASMA (PTG) all")] = g("multigpu", "DPLASMA (PTG)", n=92160, gpus=8)
K[("mg92", "Dagger.jl")] = g("multigpu", "Dagger.jl", n=92160, gpus=8)
def sm(series, kind, **kw):
    return med(pick(df, series, kind, **kw))
for s_ in ("pageable", "pinned"):
    for n in (20480, 40960, 61440):
        K[("gpu", s_, n)] = sm(s_, "gpu1", n=n, gpus=1, kernel="potrf")
    for gp in (1, 2, 4, 8):
        K[("mg", s_, gp)] = sm(s_, "mg", n=61440, gpus=gp, kernel="potrf")
        K[("gemm", s_, gp)] = sm(s_, "gemm", n=32768, gpus=gp, kernel="gemm")
    K[("mg92", s_)] = sm(s_, "mg", n=92160, gpus=8, kernel="potrf")
dag_lean = g("fixgpu", "Dagger.jl", "lean", n=40960)     # Dagger.jl with PaRSEC.jl's GPU kernels
ONE_CORE = [K[("cpu", s, 1)] for s in ("PaRSEC.jl",) + BASE if K[("cpu", s, 1)] == K[("cpu", s, 1)]]

# ─── cost per task (FINinsert: insert_profile.jl; FINjlprof: insert_jlprof.jl) ──
INS = {}
for line in _log(FIN + "insert"):
    if line.startswith("INSERT "):
        kv = _kv(line)
        if int(kv["rep"]) > 1:
            for what in ("insert_s", "total_s"):
                INS.setdefault((kv["kind"], int(kv["nb"]), what), []).append(float(kv[what]))
INS = {k_: _median(v_) for k_, v_ in INS.items()}
def ins(kind, nb, what="total_s"): return INS.get((kind, nb, what), NAN)
# share of the inserting thread's samples in PaRSEC's insert function: the self time of the
# Julia frame that calls it (_insert_task), over the samples of the loop that inserts
_rows, _on = [], False
for line in _log(FIN + "insert"):
    if line.startswith("PROFILE of the inserting thread"): _on = True; continue
    if _on and line.startswith("Total snapshots"): break
    m_ = re.match(r"\s*(\d+)\s+(\d+)\s+(\S+)\s+(\d+)\s+(.*)$", line) if _on else None
    if m_: _rows.append((int(m_.group(1)), int(m_.group(2)), m_.group(3), m_.group(5)))
_c_self = sum(o_ for c_, o_, f_, fn_ in _rows if fn_.startswith("_insert_task"))
_loop = max([c_ for c_, o_, f_, fn_ in _rows if fn_.startswith("cholesky!")] or [0])
INS_C_SHARE = _c_self / _loop if _loop else NAN
JL = {}
for line in _log(FIN + "jlprof"):
    if line.startswith("JLPROF "):
        kv = _kv(line)
        if int(kv["rep"]) > 1:
            JL.setdefault("us", []).append(float(kv["us_per_task"])); JL.setdefault("bytes", []).append(float(kv["bytes_per_task"]))
            JL["threads"] = [int(kv["threads"])]; JL["tasks"] = [int(kv["tasks"])]
JL = {k_: _median(v_) for k_, v_ in JL.items()}
def jl(k_): return JL.get(k_, NAN)

# ─── page-locking with PaRSEC.pin (PIN lines of FINchol), one call per 32 MB tile ─
PIN = {}
for line in _log(FIN + "chol"):
    if line.startswith("PIN "):
        kv = _kv(line)
        if int(kv["rep"]) > 1 and int(kv["n"]) == 61440:
            d_ = PIN.setdefault(int(kv["gpus"]), {"pin_s": [], "unpin_s": [], "tiles": int(kv["tiles"]), "GB": float(kv["GB"])})
            d_["pin_s"].append(float(kv["pin_s"])); d_["unpin_s"].append(float(kv["unpin_s"]))
for d_ in PIN.values():
    d_["pin_s"] = _median(d_["pin_s"]); d_["unpin_s"] = _median(d_["unpin_s"])
    d_["ms_per_tile"] = 1e3 * d_["pin_s"] / d_["tiles"]
def pin_ms(gpus): return PIN.get(gpus, {}).get("ms_per_tile", NAN)
REG = json.load(open(os.path.join(NS, "registration.json"))) if os.path.exists(os.path.join(NS, "registration.json")) else []

# ─── CPU task profile (FINcpuprof: PaRSEC.profile, 64 threads, first run) ────
CPROF = {}
for line in _log(FIN + "cpuprof"):
    if line.startswith("PROFILE ") and " gpus=0 " in line:
        kv = _kv(line); CPROF[kv["task"].rstrip("!")] = (int(kv["count"]), float(kv["seconds"]))
    elif line.startswith("BENCH ") and "device=cpu" in line:
        kv = _kv(line); CPROF_WALL = (float(kv["seconds"]), int(kv["threads"]))
if CPROF:
    _t, _th = CPROF_WALL
    CPROF_BODY = 100 * sum(s_ for c_, s_ in CPROF.values()) / (_t * _th)
    CPROF_GEMM_MS = 1e3 * CPROF["gemm"][1] / CPROF["gemm"][0] if "gemm" in CPROF else NAN

# ─── traces of the final job (nsys_extract.py, gpu_bins.py, mgpu_stats.py) ───
MG8 = _json(latest("gpu8_prepin"), "mgpu")
GM8, GM8D = _json(latest("gemm8_prepin"), "mgpu"), _json("dpl_gemm8", "mgpu")

HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "tables.py")).read())
exec(open(os.path.join(HERE, "findings.py")).read())
exec(open(os.path.join(HERE, "narrative.py")).read())
