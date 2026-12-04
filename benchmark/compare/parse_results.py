"""Turn the campaign logs (results/<section>.log) into results/results.csv.

Julia systems print "BENCH key=value ..." lines. DPLASMA prints
  [****] TIME(s) t : dpotrf PxQxg= ... : g gflops - ENQ&PROG&DEST t2 : g2 gflops ...
for PTG and "[****] TIME(s) t : PxQ= ... : g gflops" for DTD. For PTG the whole taskpool
lifetime (ENQ&PROG&DEST) is used, which is what the Julia timings cover; the factorisation
time alone is kept as seconds_core. Distributed runs (dist_*.log) add the number of MPI
ranks; every other run has one."""
import csv, glob, os, re, sys

res = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/parsec-jl-build/results")
rows = []
for path in sorted(glob.glob(os.path.join(res, "*.log"))):
    section = os.path.basename(path)[:-4]
    rep = {}
    for line in open(path, errors="replace"):
        line = line.strip()
        if line.startswith("BENCH "):
            kv = dict(re.findall(r"(\w+)=(\S+)", line))
            # the multigpu section runs PaRSEC.jl a second time on 2 GPUs with unpatched PaRSEC
            # master (one repetition); that run is the second rep=1 of the same configuration
            k1 = (section, kv["system"], kv["gpus"], kv["n"], kv["kernel"], kv.get("variant", ""))
            if kv.get("rep") == "1":
                rep[k1] = rep.get(k1, 0) + 1
                if section == "multigpu" and kv["system"] == "PaRSEC.jl" and rep[k1] == 2:
                    kv["variant"] = "unpatched-master"
            elif rep.get(k1, 0) == 2 and section == "multigpu" and kv["system"] == "PaRSEC.jl":
                kv["variant"] = "unpatched-master"
            # the follow-up exported BENCH_DEVICE_SCALARS=0 for every run; it means nothing on CPUs
            if kv["device"] == "cpu" and "variant" in kv:
                kv["variant"] = "+".join(v for v in kv["variant"].split("+") if v != "hostscalars")
            rows.append(dict(section=section, system=kv["system"], kernel=kv["kernel"], device=kv["device"],
                             threads=int(kv["threads"]), gpus=int(kv["gpus"]), n=int(kv["n"]), nb=int(kv["nb"]),
                             rep=int(kv.get("rep", 1)), seconds=float(kv["seconds"]), seconds_core="",
                             gflops=float(kv["gflops"]), check=kv["check"], variant=kv.get("variant", ""),
                             ranks=int(kv.get("ranks", 1))))
        elif line.startswith("DPLASMA ") and "TIME(s)" in line:
            m = re.match(r"DPLASMA bin=(\S+)(?: ranks=(\d+))? args=\[(.*?)\]", line)
            binary, ranks, args = m.group(1), int(m.group(2) or 1), m.group(3)
            if args == "profile":
                continue
            a = args.split()
            def opt(flag, default=None):
                return a[a.index(flag) + 1] if flag in a else default
            n = int(opt("-N")); nb = int(opt("-t")); th = int(opt("-c")); g = int(opt("-g", 0))
            kernel = "gemm" if "dgemm" in binary else "potrf"
            system = "DPLASMA (DTD)" if binary.endswith("_dtd") else "DPLASMA (PTG)"
            core = float(re.search(r"TIME\(s\)\s+([\d.]+)", line).group(1))
            m2 = re.search(r"ENQ&PROG&DEST\s+([\d.]+)", line)
            total = float(m2.group(1)) if m2 else core
            flops = n ** 3 / 3 if kernel == "potrf" else 2.0 * n ** 3
            key = (section, binary, ranks, args)
            rep[key] = rep.get(key, 0) + 1
            rows.append(dict(section=section, system=system, kernel=kernel, device="gpu" if g > 0 else "cpu",
                             threads=th, gpus=g, n=n, nb=nb, rep=rep[key], seconds=total, seconds_core=core,
                             gflops=flops / total / 1e9, check="", variant="", ranks=ranks))
out = os.path.join(res, "results.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["section"])
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} measurements -> {out}")
