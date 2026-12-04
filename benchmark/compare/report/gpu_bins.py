"""GPU use over time in a multi-GPU trace: mean share of the GPUs computing in successive
100 ms windows of the factorization. For DPLASMA the factorization starts at the first tile
copy after the matrix has been page-locked. Writes <stem>.bins.json next to each trace.
Standard library only (system python3).

    python3 gpu_bins.py trace.sqlite [more.sqlite ...]"""
import sqlite3, sys, json

def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    kern = db.execute("SELECT start, end, deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    mem = db.execute("SELECT start FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes > 1000000").fetchall()
    reg = db.execute("""SELECT MAX(r.end) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
                        WHERE s.value LIKE 'cudaHostRegister%'""").fetchone()[0]
    starts = [m[0] for m in mem if reg is None or m[0] > reg] + [k[0] for k in kern if reg is None or k[0] > reg]
    t0 = min(starts)
    kern = [k for k in kern if k[0] >= t0]
    t1 = max(k[1] for k in kern)
    B = 0.1e9
    nb = int((t1 - t0) // B) + 1
    devs = sorted({k[2] for k in kern})
    busy = [0.0] * nb
    for d in devs:
        for s, e in merge([(s, e) for s, e, dd in kern if dd == d]):
            b = int((s - t0) // B)
            while s < e and b < nb:
                be = t0 + (b + 1) * B
                busy[b] += (min(e, be) - s) / B; s = be; b += 1
    out = {"factorization_s": (t1 - t0) / 1e9, "busy_pct": [round(100 * x / len(devs)) for x in busy]}
    json.dump(out, open(path[:-len(".sqlite")] + ".bins.json", "w"))
    print(path, out)
