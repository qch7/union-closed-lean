import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def compute_deltas(F, n):
    N = len(F)
    by_pref = [{} for _ in range(n + 1)]
    for s in F:
        for L in range(n + 1):
            pref = s & ((1 << L) - 1)
            by_pref[L].setdefault(pref, []).append(s)

    def x_cond(pref, L):
        lst = by_pref[L].get(pref, [])
        if not lst: return 0.0
        cnt = sum(1 for s in lst if (s >> L) & 1)
        return cnt / len(lst)

    deltas = []
    for k in range(n):
        dk = 0.0
        for pref, lst in by_pref[k].items():
            w = len(lst) / N
            xk = x_cond(pref, k)
            if xk <= 0.0 or xk >= 1.0:
                continue
            dk += w * D(xk)
            p0 = pref
            p1 = pref | (1 << k)
            dist = {(p0, p1): 1.0}
            for i in range(k + 1, n):
                contrib = 0.0
                ndist = {}
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i)
                    yi = x_cond(b, i)
                    contrib += prob * (h(max(xi, yi)) - 0.5 * (h(xi) + h(yi)))
                    p00 = 1.0 - max(xi, yi)
                    p11 = min(xi, yi)
                    p10 = max(0.0, xi - yi)
                    p01 = max(0.0, yi - xi)
                    bit = 1 << i
                    if p00 > 0: ndist[(a, b)] = ndist.get((a, b), 0.0) + prob * p00
                    if p11 > 0: ndist[(a | bit, b | bit)] = ndist.get((a | bit, b | bit), 0.0) + prob * p11
                    if p10 > 0: ndist[(a | bit, b)] = ndist.get((a | bit, b), 0.0) + prob * p10
                    if p01 > 0: ndist[(a, b | bit)] = ndist.get((a, b | bit), 0.0) + prob * p01
                dk += w * 2.0 * xk * (1.0 - xk) * contrib
                dist = ndist
        deltas.append(dk)
    return deltas

n = 4
low_p_cnt = 0
sum_le0 = 0
max_le0 = 0
min_sum = 1e9
min_sum_info = None
min_ratio = 1e9
min_ratio_info = None

for mask in range(1, 1 << (1 << n)):
    F = [s for s in range(1 << n) if (mask >> s) & 1]
    sz = len(F)
    if sz < 2: continue
    # Quick check p_max < 0.5
    ok = True
    ps = []
    for i in range(n):
        c = sum(1 for s in F if (s >> i) & 1)
        if 2 * c >= sz:
            ok = False
            break
        ps.append(c / sz)
    if not ok:
        continue
    low_p_cnt += 1
    ds = compute_deltas(F, n)
    sd = sum(ds)
    md = max(ds)
    if md <= 1e-12: max_le0 += 1
    if sd <= 1e-12: sum_le0 += 1
    if sd < min_sum:
        min_sum = sd
        min_sum_info = (F, ps, ds)
    H = math.log2(sz)
    r = sd / ((0.5 - max(ps)) * H)
    if r < min_ratio:
        min_ratio = r
        min_ratio_info = (F, ps, ds)

print(f"n=4 total uniform subsets with p_max < 0.5: {low_p_cnt}")
print(f"  max_k Delta_k <= 0: {max_le0}")
print(f"  sum_k Delta_k <= 0: {sum_le0}")
F, ps, ds = min_sum_info
print(f"Min sum_k Delta_k = {min_sum:+.6f} (|F|={len(F)}, ps={[round(p,4) for p in ps]}, ds={[round(d,5) for d in ds]})")
print(f"  F = {[format(s,'04b')[::-1] for s in F]}")
F2, ps2, ds2 = min_ratio_info
print(f"Min sum_k Delta_k / ((0.5-pmax)*H) = {min_ratio:+.6f} (|F|={len(F2)}, ps={[round(p,4) for p in ps2]}, ds={[round(d,5) for d in ds2]})")
print(f"  F2 = {[format(s,'04b')[::-1] for s in F2]}")
