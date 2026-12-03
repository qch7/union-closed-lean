import math, random, numpy as np, torch

torch.set_num_threads(4)

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def eval_pH_dec(elems, n):
    N = len(elems)
    H_tot = math.log2(N)
    if H_tot < 1e-12: return 1.0, []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    m = 0; prev_H = 0.0; num = 0.0
    for b in order:
        m |= (1 << b)
        cur_H = sub_H_fast(elems, m)
        dh = cur_H - prev_H
        prev_H = cur_H
        num += dh * ps[b]
    return num / H_tot, sorted(ps, reverse=True)

# 1. TEST BLOCK-CUBE UC FAMILIES (exact asymptotic formula for pH_dec!!):
# In a block-cube UC family on m blocks (weights w_j), let order be decreasing P_j!
# Wait: for a template family T with dominant weights alpha_r:
# At block j in decreasing P order, what is H(A_j | A_{<j})?!
# On each template r, block j has '*' (entropy w_j) or '0'/'1' (entropy 0)!
# Because blocks have size K * w_j -> inf, knowing A_{<j} ALREADY identifies which templates are consistent,
# and WITHIN each template r, block j is independent of earlier blocks, so:
#   (1/K) H(A_j | A_{<j}) = w_j * c_{*, j}   (INDEPENDENT OF ORDER!!)
# WAIT A SECOND!! CHECK THAT!!
# In ANY block-cube family (as K -> inf), (1/K) H(A_j | A_{<j}) = w_j * c_{*, j} REGARDLESS OF ORDER!
# So pH = (sum_j w_j c_{*, j} P_j) / (sum_j w_j c_{*, j})!!
# Let's test 20,000 multi-template UC block-cube families RIGHT NOW!!
OR_TABLE = {(0,0):0,(0,1):1,(0,2):2,(1,0):1,(1,1):1,(1,2):1,(2,0):2,(2,1):1,(2,2):2}
def close_templates(gens):
    S = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(S)
        for a in lst:
            for b in lst:
                u = tuple(OR_TABLE[(x, y)] for x, y in zip(a, b))
                if u not in S: S.add(u); changed = True
    return list(S)

rng = random.Random(2026)
min_bc = 2.0; wit_bc = None
for m in [4, 5, 6, 7]:
    w = np.ones(m)
    for trial in range(4000):
        k = rng.choice([2, 3, 4, 5])
        nstars = rng.choice([1, 2, 3])
        gens = []
        for _ in range(k):
            t = [rng.choice([0, 1]) for _ in range(m)]
            for pos in rng.sample(range(m), min(nstars, m)): t[pos] = 2
            gens.append(tuple(t))
        T = close_templates(gens)
        if len(T) > 60: continue
        es = [sum(1 for x in t if x == 2) for t in T]
        H = max(es)
        if H == 0: continue
        dom = [T[i] for i in range(len(T)) if es[i] == H]
        if len(dom) < 2: continue
        # Check with UNIFORM weights (true uniform UC realization!) AND random Dirichlet weights!
        for wt_mode in ["unif", "dir"]:
            if wt_mode == "unif":
                a = np.ones(len(dom)) / len(dom)
            else:
                raw = np.array([rng.expovariate(1.0) for _ in dom])
                a = raw / raw.sum()
            num = 0.0
            P = np.zeros(m); cs = np.zeros(m)
            for j in range(m):
                c1 = sum(a[r] for r in range(len(dom)) if dom[r][j] == 1)
                c2 = sum(a[r] for r in range(len(dom)) if dom[r][j] == 2)
                P[j] = c1 + 0.5 * c2; cs[j] = c2
                num += c2 * P[j]
            val = num / H
            if val < min_bc - 1e-9:
                min_bc = val; wit_bc = (m, wt_mode, H, val, P.copy(), cs.copy(), dom[:6], a.copy())
print(f"[BLOCK-CUBE UC 16000 trials] MIN p_H = {min_bc:.8f}")
if wit_bc and min_bc < 0.5 - 1e-6:
    print(f"  COUNTEREXAMPLE!! m={wit_bc[0]}, mode={wit_bc[1]}, H={wit_bc[2]}, pH={wit_bc[3]:.6f}")
    print(f"  P={np.round(wit_bc[4],4)}, cs={np.round(wit_bc[5],4)}")
    print(f"  dom={wit_bc[6]}, a={np.round(wit_bc[7],4)}")

# 2. TEST EXPLICIT F = ({0} x F0) U ({1} x {0,1}^K) where F0 is ANY UC family on K bits (e.g. K=5,6,7)!
# Specifically test F0 = up-set / down-set? no, F0 = sparse UC with LOW marginals (like K_3 or chain or star)!
min_f01 = 2.0; wit_f01 = None
for K in [4, 5, 6, 7]:
    cube = [(1 << K) | x for x in range(1 << K)]
    # Test 500 random UC families F0 on K bits
    for _ in range(400):
        gens = [0] + rng.sample(range(1, 1 << K), rng.choice([2, 3, 4, 5]))
        # Close F0
        s = set(gens); lst = list(s); idx = 0
        while idx < len(lst):
            a = lst[idx]
            for j in range(idx + 1):
                u = a | lst[j]
                if u not in s: s.add(u); lst.append(u)
            idx += 1
        fam = lst + cube
        v, ps = eval_pH_dec(fam, K + 1)
        if v < min_f01 - 1e-9:
            min_f01 = v; wit_f01 = (K, len(lst), len(fam), v, ps)
print(f"[F0 U (1 x cube), K=4..7] MIN p_H(dec) = {min_f01:.8f}")
if wit_f01:
    print(f"  worst: K={wit_f01[0]}, |F0|={wit_f01[1]}, |F|={wit_f01[2]}, pH={wit_f01[3]:.8f}, ps={np.round(wit_f01[4],4)}")

# 3. TEST F0 U F1 WHERE F1 IS AN UP-SET (NOT full cube! e.g. F1 = {S : |S| >= t}, F0 = UC family of size <= |F1|!)
min_up = 2.0; wit_up = None
for K in [5, 6, 7]:
    for thr in [1, 2, 3]:
        F1 = [(1 << K) | x for x in range(1 << K) if bin(x).count("1") >= thr]
        for _ in range(200):
            gens = [0] + rng.sample(range(1, 1 << K), rng.choice([2, 3, 4, 5]))
            s = set(gens); lst = list(s); idx = 0
            while idx < len(lst):
                a = lst[idx]
                for j in range(idx + 1):
                    u = a | lst[j]
                    if u not in s: s.add(u); lst.append(u)
                idx += 1
            # Since F1 is an up-set of {0,1}^K, F0 U F1 is ALWAYS UC!
            fam = lst + F1
            v, ps = eval_pH_dec(fam, K + 1)
            if v < min_up - 1e-9:
                min_up = v; wit_up = (K, thr, len(lst), len(F1), v, ps)
print(f"[F0 U (1 x upset), K=5..7] MIN p_H(dec) = {min_up:.8f}")
if wit_up:
    print(f"  worst: K={wit_up[0]}, thr={wit_up[1]}, |F0|={wit_up[2]}, |F1|={wit_up[3]}, pH={wit_up[4]:.8f}, ps={np.round(wit_up[5],4)}")
