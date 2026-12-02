"""Simulator DES: antrean konseling (WRR/FCFS, aging, override) dan penggantian kompetensi.
Jalankan: python simulator.py   (menulis hasil.json; butuh numpy dan scipy)"""
import heapq, json
from collections import deque
import numpy as np
from scipy.stats import wilcoxon

BASE, N, REP, RHO = 20261105, 10000, 30, [0.6, 0.9, 1.2, 1.5]
SIG, MU = 0.55, np.log(45) - 0.55**2 / 2
P = [0.28, 0.25, 0.18, 0.12, 0.17]

def demand(sc, rep):
    r = np.random.default_rng(BASE + sc * 1000 + rep)
    a = np.cumsum(r.exponential(45 / (RHO[sc] * 6), N))
    d = r.lognormal(MU, SIG, N)
    s = r.integers(0, 4, N)
    high = r.random(N) < 0.2
    keep = r.random(N) >= 0.08
    crisis = high & (r.random(N) < 0.1)   # ditarik terakhir: aliran lain tidak berubah
    return [x[keep].tolist() for x in (a, d, high, s, crisis)]

def queue_run(data, policy="wrr", T=None, K=1, override=False):
    A, D, H, S, C = data
    m = len(A); W = [0.0] * m; busy = []; free = 6; i = 0; queued = 0; count = 0
    fq, cq = deque(), deque()
    hq = [deque() for _ in range(4)]; lq = [deque() for _ in range(4)]; credit = [0.0] * 4
    while i < m or busy or queued:
        if i < m and (not busy or A[i] <= busy[0]):
            t = A[i]
            if policy == "fcfs": fq.append(i)
            elif override and C[i]: cq.append(i)
            else: (hq if H[i] else lq)[S[i]].append(i)
            queued += 1; i += 1
        else:
            t = heapq.heappop(busy); free += 1
        while free and queued:
            if policy == "fcfs": j = fq.popleft()
            elif cq: j = cq.popleft()
            else:
                total, best, top = 0.0, -1, None
                for p in range(4):
                    h = len(hq[p]); q = h + len(lq[p])
                    if q:
                        w = 1 + h / q; total += w; credit[p] += w
                        if top is None or credit[p] > top: top, best = credit[p], p
                credit[best] -= total; count += 1
                if T is not None and count % K == 0 and lq[best] and t - A[lq[best][0]] >= T:
                    j = lq[best].popleft()
                else:
                    j = hq[best].popleft() if hq[best] else lq[best].popleft()
            queued -= 1; free -= 1; W[j] = t - A[j]; heapq.heappush(busy, t + D[j])
    W, H, C = np.array(W), np.array(H), np.array(C)
    return dict(all=W.mean(), high=W[H].mean(), low=W[~H].mean(), p95=np.percentile(W, 95),
                p95low=np.percentile(W[~H], 95), cmean=W[C].mean(), cmax=W[C].max(), done=len(W))

def references(sc, rep, drift):
    r = np.random.default_rng(BASE + sc * 1000 + rep + 777)
    if not drift: return r.choice(5, N, p=P).tolist()
    return np.concatenate([r.choice(5, N // 4, p=np.roll(P, 2 * b)) for b in range(4)]).tolist()

def faults(seq, policy, frames=3):
    nxt, seen = [0] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = seen.get(seq[i], 10**9); seen[seq[i]] = i
    mem, key, freq, n = [], {}, [0.0] * 5, 0
    for i, p in enumerate(seq):
        if policy == "decay": freq = [f * 0.995 for f in freq]
        freq[p] += 1
        if p not in mem:
            n += 1
            if len(mem) == frames:
                if policy == "opt": v = max(mem, key=lambda x: key[x])
                elif policy in ("fifo", "lru"): v = min(mem, key=lambda x: key[x])
                elif policy == "lfu": v = min(mem, key=lambda x: (freq[x], key[x]))   # seri: paling lama tak dipakai
                else: v = min(mem, key=lambda x: freq[x])
                mem.remove(v)
            mem.append(p)
            if policy == "fifo": key[p] = i
        if policy in ("lru", "lfu"): key[p] = i
        if policy == "opt": key[p] = nxt[i]
    return n

def summary(rows):
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))] for k in rows[0]}

def main():
    out = {"queue": {}, "tests": {}, "sweep": {}, "skill": {}, "skilltests": {}}
    cfg = {"fcfs": dict(policy="fcfs"), "wrr": {}, "naive": dict(T=120), "quota": dict(T=60, K=4),
           "ovr": dict(override=True), "quota_ovr": dict(T=60, K=4, override=True)}
    sweep = [(60,1),(120,1),(240,1),(480,1),(60,4),(60,3),(120,4),(120,3),(120,2),(240,3)]
    for sc, rho in enumerate(RHO):
        raw = {k: [] for k in cfg}; sw = {c: [] for c in sweep}
        for rep in range(REP):
            d = demand(sc, rep)
            for k, kw in cfg.items(): raw[k].append(queue_run(d, **kw))
            if rho in (0.9, 1.2):
                for T, K in sweep: sw[(T, K)].append(queue_run(d, T=T, K=K))
        out["queue"][rho] = {k: summary(v) for k, v in raw.items()}
        if rho in (0.9, 1.2): out["sweep"][rho] = {f"{T},{K}": summary(v) for (T, K), v in sw.items()}
        t = {}
        for a, b in [("wrr","fcfs"),("quota","wrr"),("quota_ovr","wrr"),("quota_ovr","quota"),("naive","wrr")]:
            for m in ("all", "high", "p95low", "cmean"):
                x = np.array([r[m] for r in raw[a]]); y = np.array([r[m] for r in raw[b]])
                t[f"{a}-{b}:{m}"] = [float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0, float(np.median(x - y))]
        out["tests"][rho] = t
        print("antrean selesai", rho, flush=True)
    for sc, rho in enumerate(RHO):
        for drift in (False, True):
            if drift and sc: continue
            res = {p: [] for p in ("opt","fifo","lru","lfu","decay")}
            for rep in range(REP):
                s = references(sc, rep, drift)
                for p in res: res[p].append(faults(s, p))
            name = f"{rho},{'drift' if drift else 'stationary'}"
            out["skill"][name] = {p: [float(np.mean(v)), float(np.std(v, ddof=1))] for p, v in res.items()}
            out["skilltests"][name] = {f"{a}-{b}": float(wilcoxon(res[a], res[b]).pvalue)
                for a, b in [("opt","fifo"),("opt","lru"),("lfu","lru"),("lfu","fifo"),("decay","lru")]}
    json.dump(out, open("hasil.json", "w"), indent=1)

if __name__ == "__main__":
    main()
