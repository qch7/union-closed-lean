import math, random, numpy as np

def H_dist(counts, N):
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def H_A_union_B_given_B(FA, FB):
    # Exact E_{b in FB}[ H(A U b) ] where A ~ Unif(FA)
    NA = len(FA); NB = len(FB)
    tot = 0.0
    for b in FB:
        counts = {}
        for a in FA:
            u = a | b
            counts[u] = counts.get(u, 0) + 1
        tot += H_dist(counts, NA)
    return tot / NB

def close_uc(gens, cap=1024):
    s = set(gens); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# 1. Check ALL 113 3-bit UC families + 500 4-bit UC + 500 5-bit UC + SA on n=5,6,7,8!
# Measure:
#   R_self(F) := (H(A) - H(A U B | B)) / H(A)   [ORDER-INDEPENDENT LOWER BOUND ON sum H_j p_j / H!!]
#   R_I(F)    := I(A U B; B) / H(A)             [EVEN SIMPLER: H(A U B) - H(A U B | B)!]
#   R_CR(F0, F1) := (H(F0) - H(A0 U B1 | B1) + H(F1) - H(A0 U B1 | A0)) / H(F0)  [ORDER-INDEPENDENT LOWER BOUND ON CROSS-REIMER!!]

print("=== 1. ORDER-INDEPENDENT LOWER BOUND R_self(F) = (H(A) - H(A U B | B)) / H(A) ===")
# Check chains first!
for n in [1, 2, 3, 5, 10, 20, 40, 80]:
    fam = [(1 << k) - 1 for k in range(n + 1)]
    H = math.log2(len(fam))
    hcond = H_A_union_B_given_B(fam, fam)
    print(f"  Chain n={n:2d} (|F|={len(fam):2d}): (H - H(AUB|B))/H = {(H - hcond)/H:.6f}")

# Check {0} U (1 x {0,1}^K)
for K in [1, 2, 3, 5, 7]:
    fam = [0] + [(1 << K) | x for x in range(1 << K)]
    H = math.log2(len(fam))
    hcond = H_A_union_B_given_B(fam, fam)
    print(f"  0 U 1xCube K={K}: (H - H(AUB|B))/H = {(H - hcond)/H:.6f}")

# Check ALL 3-bit UC families (exhaustive!)
seen3 = set()
from itertools import combinations
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    s = set(elems)
    ok = True
    for a in elems:
        for b in elems:
            if (a | b) not in s: ok = False; break
        if not ok: break
    if ok: uc3.append(elems)

min_r3 = 9.0; wit3 = None
min_I3 = 9.0; witI3 = None
for fam in uc3:
    H = math.log2(len(fam))
    hcond = H_A_union_B_given_B(fam, fam)
    r = (H - hcond) / H
    if r < min_r3: min_r3 = r; wit3 = (fam, r)
    # Also H(A U B)
    cnt = {}
    for a in fam:
        for b in fam:
            u = a | b; cnt[u] = cnt.get(u, 0) + 1
    Hub = H_dist(cnt, len(fam)**2)
    rI = (Hub - hcond) / H
    if rI < min_I3: min_I3 = rI; witI3 = (fam, rI, Hub/H)

print(f"\n  EXHAUSTIVE 3-bit UC ({len(uc3)} fams):")
print(f"    MIN (H - H(AUB|B))/H = {min_r3:.6f} | wit={wit3}")
print(f"    MIN I(AUB; B)/H      = {min_I3:.6f} | wit={witI3}")

# SA search on n = 4, 5, 6, 7, 8 directly minimizing R_self(F) = (H - H(AUB|B))/H!!
rng = random.Random(2026)
print("\n=== 2. SA ATTACK ON R_self(F) = (H(A) - H(A U B | B)) / H(A) (n=4..8) ===")
for n in [4, 5, 6, 7, 8]:
    best_r = 9.0; wit = None
    for restart in range(15):
        gens = [0] + rng.sample(range(1, 1 << n), rng.randint(3, min(8, n + 2)))
        fam = close_uc(gens, cap=128)
        if fam is None or len(fam) < 3: continue
        H = math.log2(len(fam))
        cur = (H - H_A_union_B_given_B(fam, fam)) / H
        if cur < best_r: best_r = cur; wit = (len(fam), cur, list(gens))
        for s in range(180):
            T = 0.02 * (0.01 ** (s / 180))
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 12:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                ng.pop(rng.randint(1, len(ng) - 1))
            else:
                idx = rng.randint(1, len(ng) - 1)
                nx = ng[idx] ^ (1 << rng.randint(0, n - 1))
                if nx > 0 and nx not in ng: ng[idx] = nx
            nfam = close_uc(ng, cap=128)
            if nfam is None or len(nfam) < 3: continue
            nH = math.log2(len(nfam))
            nv = (nH - H_A_union_B_given_B(nfam, nfam)) / nH
            if nv < best_r: best_r = nv; wit = (len(nfam), nv, list(ng))
            if nv < cur or rng.random() < math.exp((cur - nv) / max(T, 1e-9)):
                gens = ng; fam = nfam; cur = nv
    print(f"  n={n}: MIN (H - H(AUB|B))/H = {best_r:.6f} | |F|={wit[0]} gens={wit[2][:8]}")

# 3. Check ORDER-INDEPENDENT CROSS-REIMER BOUND:
#    R_CR(F0, F1) = (H(F0) - H(A0 U B1 | B1) + H(F1) - H(A0 U B1 | A0)) / H(F0)
print("\n=== 3. ORDER-INDEPENDENT CROSS-REIMER LOWER BOUND ON UC SPLITS (n=4..7) ===")
min_cr_lb = 9.0; wit_cr_lb = None
min_h0_only = 9.0
for n in [4, 5, 6, 7]:
    for _ in range(300):
        gens = [0] + rng.sample(range(1, 1 << n), rng.choice([3, 4, 5]))
        f = close_uc(gens, cap=128)
        if f is None or len(f) < 4: continue
        for b0 in range(n):
            F0 = [e for e in f if not ((e >> b0) & 1)]
            F1 = [e for e in f if ((e >> b0) & 1)]
            if len(F0) < 2 or len(F1) < 2: continue
            H0 = math.log2(len(F0)); H1 = math.log2(len(F1))
            t0 = H0 - H_A_union_B_given_B(F0, F1)
            t1 = H1 - H_A_union_B_given_B(F1, F0)
            val = (t0 + t1) / H0
            if val < min_cr_lb:
                min_cr_lb = val; wit_cr_lb = (n, len(F0), len(F1), round(t0/H0,4), round(t1/H0,4), round(val,6))
            if t0 / H0 < min_h0_only:
                min_h0_only = t0 / H0

print(f"  MIN [H0 - H(A0UB1|B1) + H1 - H(A0UB1|A0)] / H0 = {min_cr_lb:.6f} | wit={wit_cr_lb}")
print(f"  MIN [H0 - H(A0UB1|B1)] / H0                    = {min_h0_only:.6f}")
