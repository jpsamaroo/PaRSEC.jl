"""Extract the GPU and host CUDA activity of the traced factorisation from an Nsight Systems
sqlite export. Writes <stem>.events.csv (one row per kernel, copy, or host call of interest)
and <stem>.summary.json. Uses only the standard library (run with the system python3).

Window: the whole timed run. When the trace page-locks host memory (PaRSEC.jl pins each tile
when a GPU task first uses it; DPLASMA pins the matrix when the taskpool is created), the
window starts at the first page-locking call and ends after the last unlocking call; otherwise
(Dagger.jl) it starts at the first copy of a full tile. Host calls kept as events:
  pin   cuMemHostRegister / cudaHostRegister and their Unregister calls
  sync  host waits for the GPU (cuEventSynchronize, cuStreamSynchronize, cuCtxSynchronize)"""
import sqlite3, sys, json, csv

def union(iv):
    tot, cs, ce = 0, None, None
    for s, e in sorted(iv):
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: tot += ce - cs; cs, ce = s, e
    return tot + (ce - cs if cs is not None else 0)

def _merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def _minus(a, b):
    """Length of the union of the intervals `a` not covered by the intervals `b`."""
    a, b = _merge(a), _merge(b)
    tot, j = 0, 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur: j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur: tot += b[k][0] - cur
            cur = max(cur, b[k][1]); k += 1
        if cur < e: tot += e - cur
    return tot

PIN = ("cuMemHostRegister", "cudaHostRegister", "cuMemHostUnregister", "cudaHostUnregister")
SYNC = ("cuEventSynchronize", "cuStreamSynchronize", "cuCtxSynchronize", "cudaStreamSynchronize",
        "cudaEventSynchronize", "cudaDeviceSynchronize")

for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    kern = db.execute("""SELECT k.start, k.end, k.streamId, k.deviceId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                         JOIN StringIds s ON s.id = k.shortName""").fetchall()
    mem = db.execute("SELECT start, end, streamId, deviceId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    api = db.execute("""SELECT r.start, r.end, r.globalTid, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                        JOIN StringIds s ON s.id = r.nameId""").fetchall()
    kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
    ev = [(s, e, "kernel", st, d, 0, n) for s, e, st, d, n in kern] + \
         [(s, e, kinds.get(k, "copy"), st, d, b, "") for s, e, st, d, k, b in mem]
    host = []
    for s, e, tid, name in api:
        base = name.split("_v")[0]
        if base in PIN: host.append((s, e, "pin", tid % 100000, -1, 0, base))
        elif base in SYNC: host.append((s, e, "sync", tid % 100000, -1, 0, base))
    sizes = {}
    for e in ev:
        if e[2] != "kernel" and e[5] >= 4096: sizes[e[5]] = sizes.get(e[5], 0) + 1
    tile = max(sizes, key=sizes.get)
    first_tile_copy = min(e[0] for e in ev if e[2] != "kernel" and e[5] == tile)
    pins = [h for h in host if h[2] == "pin"]
    if pins:
        t0 = min(h[0] for h in pins)
        t1 = max(max(h[1] for h in pins), max(e[1] for e in ev))
    else:
        t0 = first_tile_copy - 1e6
        t1 = max(e[1] for e in ev)
    w = [e for e in ev + host if e[1] > t0 and e[0] < t1]
    stem = path[:-len(".sqlite")]
    with open(stem + ".events.csv", "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["start_s", "end_s", "kind", "stream", "device", "bytes", "name"])
        for s, e, k, st, d, b, n in sorted(w):
            cw.writerow([f"{(max(s, t0) - t0) / 1e9:.7f}", f"{(min(e, t1) - t0) / 1e9:.7f}", k, st, d, b, n[:40]])
    iv = lambda kind: [(max(e[0], t0), min(e[1], t1)) for e in w if e[2] == kind]
    gpu = [(max(e[0], t0), min(e[1], t1)) for e in w if e[2] not in ("pin", "sync")]
    copies = [(max(e[0], t0), min(e[1], t1)) for e in w if e[2] in ("H2D", "D2H", "D2D", "P2P", "copy")]
    summ = {"window_s": (t1 - t0) / 1e9,
            "factorization_start_s": (first_tile_copy - t0) / 1e9,
            "tile_bytes": tile,
            "gpu_end_s": (max(e[1] for e in ev) - t0) / 1e9}
    for k in ("kernel", "H2D", "D2H", "D2D", "P2P"):
        summ[k + "_busy_s"] = union(iv(k)) / 1e9
        summ[k + "_n"] = len(iv(k))
        summ[k + "_GB"] = sum(e[5] for e in w if e[2] == k) / 1e9
    summ["any_busy_s"] = union(gpu) / 1e9
    summ["copy_only_s"] = _minus(copies, iv("kernel")) / 1e9
    summ["idle_s"] = summ["window_s"] - summ["any_busy_s"]
    # GPU idle time during which the host was page-locking or unlocking memory
    summ["idle_while_pinning_s"] = _minus(iv("pin"), gpu) / 1e9
    summ["pin_s"] = union(iv("pin")) / 1e9
    summ["pin_n"] = len(iv("pin"))
    summ["sync_s"] = sum(e - s for s, e in iv("sync")) / 1e9
    summ["sync_n"] = len(iv("sync"))
    summ["small_copies"] = sum(1 for e in w if e[2] in ("H2D", "D2H") and e[5] < 4096)
    summ["kernel_sum_s"] = sum(e - s for s, e in iv("kernel")) / 1e9
    top = db.execute("""SELECT s.value, COUNT(*), SUM(r.end - r.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                        JOIN StringIds s ON s.id = r.nameId WHERE r.start >= ? AND r.end <= ?
                        GROUP BY s.value ORDER BY SUM(r.end - r.start) DESC LIMIT 8""", (t0, t1)).fetchall()
    summ["host_api_top"] = [(n, c, t / 1e9) for n, c, t in top]
    json.dump(summ, open(stem + ".summary.json", "w"), indent=1)
    print(stem, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items() if k != "host_api_top"}))
