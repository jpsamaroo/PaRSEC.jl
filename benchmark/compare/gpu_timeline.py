"""Summarise an Nsight Systems sqlite export: GPU busy time per category over the window
of the last factorisation (from the first to the last GPU activity after the last gap
of more than `gap` seconds, or the whole capture)."""
import sqlite3, sys, json
path = sys.argv[1]
db = sqlite3.connect(path)
def q(sql):
    try: return db.execute(sql).fetchall()
    except sqlite3.OperationalError: return []
kern = q("""SELECT k.start, k.end, k.streamId, k.deviceId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id = k.shortName""")
mem = q("""SELECT start, end, streamId, deviceId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY""")
ev = [(s, e, 'kernel', st, d, name) for s, e, st, d, name in kern] + \
     [(s, e, {1: 'H2D', 2: 'D2H', 8: 'D2D', 10: 'P2P'}.get(k, 'copy%d' % k), st, d, b) for s, e, st, d, k, b in mem]
ev.sort()
# window: last burst of activity (split at idle gaps > 0.2 s)
gap = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
start = 0
for i in range(1, len(ev)):
    if ev[i][0] - max(e[1] for e in ev[start:i]) > gap * 1e9 if i - start < 50 else ev[i][0] - ev[i-1][1] > gap * 1e9:
        start = i
w = ev[start:]
t0 = min(e[0] for e in w); t1 = max(e[1] for e in w)
def union(iv):
    iv = sorted(iv); tot = 0; cs, ce = None, None
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: tot += ce - cs; cs, ce = s, e
    return tot + (ce - cs if cs is not None else 0)
out = {"window_s": (t1 - t0) / 1e9, "streams": len(set((e[4], e[3]) for e in w))}
for cat in ['kernel', 'H2D', 'D2H', 'D2D', 'P2P']:
    iv = [(e[0], e[1]) for e in w if e[2] == cat]
    out[cat + "_busy_s"] = union(iv) / 1e9
    out[cat + "_count"] = len(iv)
    if cat != 'kernel':
        out[cat + "_GB"] = sum(e[5] for e in w if e[2] == cat) / 1e9
out["any_busy_s"] = union([(e[0], e[1]) for e in w]) / 1e9
out["kernel_sum_s"] = sum(e[1] - e[0] for e in w if e[2] == 'kernel') / 1e9
names = {}
for e in w:
    if e[2] == 'kernel':
        names[e[5]] = names.get(e[5], 0) + (e[1] - e[0]) / 1e9
out["top_kernels"] = sorted(((round(v, 4), k[:60]) for k, v in names.items()), reverse=True)[:6]
# concurrency: average number of kernels running when at least one runs
out["kernel_concurrency"] = out["kernel_sum_s"] / out["kernel_busy_s"] if out["kernel_busy_s"] else 0
print(json.dumps(out, indent=1))
