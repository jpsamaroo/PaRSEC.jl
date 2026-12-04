"""Per-GPU view of an Nsight Systems trace (sqlite export) of a multi-GPU run: how busy each
GPU is, what it copies and from where, which host threads launch its work, and what the
host threads wait on. Writes <stem>.mgpu.json next to each trace (per GPU: kernel time, data
moved by kind and number of tile copies). Uses only the standard library (system python3).

    python3 mgpu_stats.py trace.sqlite [more.sqlite ...]"""
import sqlite3, sys, collections, json

def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def busy(iv): return sum(e - s for s, e in merge(iv))

KIND = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}

for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    q = lambda sql, *a: db.execute(sql, a).fetchall()
    kern = q("SELECT start, end, deviceId, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL")
    mem = q("SELECT start, end, deviceId, copyKind, bytes, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY")
    api = q("""SELECT r.start, r.end, r.globalTid, r.correlationId, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
               JOIN StringIds s ON s.id = r.nameId""")
    t0 = min(min(k[0] for k in kern), min(m[0] for m in mem if m[4] > 1 << 20))
    t1 = max(max(k[1] for k in kern), max(m[1] for m in mem))
    W = (t1 - t0) / 1e9
    print(f"== {path}: GPU window {W:.2f} s (first tile copy or kernel to last GPU operation)")
    tid_of = {c: tid for _, _, tid, c, _ in api}
    devs = sorted({k[2] for k in kern})
    js = {"window_s": W, "gpus": []}
    print(f"{'GPU':>3} {'kernels':>7} {'busy s':>7} {'busy %':>6} {'H2D GB':>7} {'D2H GB':>7} {'P2P/D2D GB':>10} "
          f"{'copy-only s':>11} {'launch thr':>10}")
    for d in devs:
        K = [(s, e) for s, e, dd, _ in kern if dd == d]
        C = [(s, e) for s, e, dd, k, b, _ in mem if dd == d and b >= 4096]
        gb = collections.Counter()
        for s, e, dd, k, b, _ in mem:
            if dd == d: gb[KIND.get(k, "other")] += b / 1e9
        launchers = {tid_of.get(c) for _, _, dd, c in kern if dd == d}
        kb = busy(K)
        ntile = collections.Counter(KIND.get(k, "other") for s, e, dd, k, b, _ in mem if dd == d and b >= 1 << 20)
        js["gpus"].append({"gpu": d, "kernels": len(K), "busy_s": kb / 1e9, "copy_only_s": (busy(K + C) - kb) / 1e9,
                           "H2D_GB": gb["H2D"], "D2H_GB": gb["D2H"], "P2P_GB": gb["P2P"] + gb["D2D"],
                           "H2D_n": ntile["H2D"], "D2H_n": ntile["D2H"], "P2P_n": ntile["P2P"] + ntile["D2D"]})
        print(f"{d:>3} {len(K):>7} {kb / 1e9:>7.2f} {100 * kb / (t1 - t0):>6.0f} {gb['H2D']:>7.1f} {gb['D2H']:>7.1f} "
              f"{gb['P2P'] + gb['D2D']:>10.1f} {(busy(K + C) - kb) / 1e9:>11.2f} {len(launchers):>10}")
    json.dump(js, open(path[:-len(".sqlite")] + ".mgpu.json", "w"), indent=1)
    # host side: time per CUDA call, summed over threads, inside the window
    tot = collections.defaultdict(lambda: [0, 0.0, set()])
    for s, e, tid, c, name in api:
        if s >= t0 and e <= t1:
            x = tot[name.split("_v")[0]]; x[0] += 1; x[1] += (e - s) / 1e9; x[2].add(tid)
    print("host CUDA calls in the window (count, seconds summed over threads, threads):")
    for name, (n, sec, th) in sorted(tot.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"   {name:<34} {n:>8} {sec:>8.2f} s {len(th):>4}")
    # slow calls that are not expected to wait (handle creation, allocation, module loads)
    odd = [n for n in tot if any(k in n for k in ("Alloc", "Free", "Module", "Library", "Create", "Register", "Synchronize"))]
    print("   allocation / creation / registration / waits:",
          ", ".join(f"{n} {tot[n][0]}×{tot[n][1]:.2f}s" for n in sorted(odd, key=lambda n: -tot[n][1])))
    # GPU idle gaps longer than 20 ms, per device
    for d in devs:
        iv = merge([(s, e) for s, e, dd, _ in kern if dd == d] + [(s, e) for s, e, dd, k, b, _ in mem if dd == d])
        gaps = [(a[1], b[0] - a[1]) for a, b in zip(iv, iv[1:]) if b[0] - a[1] > 20e6]
        if gaps:
            print(f"   GPU {d}: {len(gaps)} idle gaps > 20 ms, {sum(g for _, g in gaps) / 1e9:.2f} s in total; largest at "
                  + ", ".join(f"{(a - t0) / 1e9:.2f} s ({g / 1e6:.0f} ms)" for a, g in sorted(gaps, key=lambda x: -x[1])[:3]))
