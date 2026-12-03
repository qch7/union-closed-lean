import math, random, numpy as np
from scipy.optimize import minimize

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def uc_closure(gens):
    fam = set(gens)
    fam.add(0)
    changed = True
    while changed:
        changed = False
        new_elems = set()
        for a in fam:
            for b in fam:
                u = a | b
                if u not in fam:
                    new_elems.add(u)
        if new_elems:
            fam |= new_elems
            changed = True
    return sorted(fam)

def compute_wp_weighted(fam, weights, order):
    # weights sum to 1
    H = 0.0
    for wt in weights:
        if wt > 1e-15:
            H -= wt * math.log2(wt)
    p = {}
    w = {}
    pref = 0
    for idx in order:
        bit = 1 << idx
        pi = 0.0
        grp_tot = {}
        grp_one = {}
        for x, wt in zip(fam, weights):
            if wt <= 1e-15:
                continue
            k = x & pref
            grp_tot[k] = grp_tot.get(k, 0.0) + wt
            if x & bit:
                pi += wt
                grp_one[k] = grp_one.get(k, 0.0) + wt
        p[idx] = pi
        wi = 0.0
        for k, tot in grp_tot.items():
            o = grp_one.get(k, 0.0)
            if 1e-15 < o < tot - 1e-15:
                wi += tot * h_bin(o / tot)
        w[idx] = wi
        pref |= bit
    return w, p, H

print("=== TEST 1: Does Delta(U(P); pi) >= 0 and cross_diff >= 0 for ALL reverse linear extensions pi? ===")
random.seed(7)
min_delta_rle = 1e9
min_cross_rle = 1e9
min_extra_rle = 1e9
worst_delta = None
worst_cross = None
worst_extra = None

for n in [3, 4, 5, 6, 7]:
    for trial in range(150):
        # random poset on 0..n-1 with edges i -> j (i < j means i < j in poset)
        p_edge = random.choice([0.15, 0.35, 0.55, 0.75])
        reach = [1 << i for i in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                if random.random() < p_edge:
                    reach[i] |= (1 << j)
        for k in range(n):
            for i in range(n):
                if (reach[i] >> k) & 1:
                    reach[i] |= reach[k]
        fam = uc_closure(reach)
        if len(fam) > 256:
            continue
        # Generate 5 random reverse linear extensions (pick any maximal element repeatedly)
        for _ in range(5):
            rem = set(range(n))
            rle = []
            while rem:
                # maximal elements in rem: no j in rem (j != i) has j in reach[i]
                maximals = [i for i in rem if all(not ((reach[i] >> j) & 1) for j in rem if j != i)]
                pick = random.choice(maximals)
                rle.append(pick)
                rem.remove(pick)
            # Check Delta(F; rle)
            wt_F = [1.0 / len(fam)] * len(fam)
            wF, pF, HF = compute_wp_weighted(fam, wt_F, rle)
            delta_F = sum(wF[i] * pF[i] for i in rle) - 0.5 * HF
            if delta_F < min_delta_rle:
                min_delta_rle = delta_F
                worst_delta = (n, len(fam), rle, delta_F)

            # Check cross_diff at rle[0]
            x1 = rle[0]
            rest = rle[1:]
            bit1 = 1 << x1
            A = [x for x in fam if not (x & bit1)]
            B = [x ^ bit1 for x in fam if (x & bit1)]
            if len(A) > 0 and len(B) > 0:
                p1 = len(B) / len(fam)
                wA, pA, HA = compute_wp_weighted(A, [1.0/len(A)]*len(A), rest)
                wB, pB, HB = compute_wp_weighted(B, [1.0/len(B)]*len(B), rest)
                cd = sum(wA[i]*pB[i] + wB[i]*pA[i] for i in rest) - HA
                g_p1 = h_bin(p1)*(p1 - 0.5) - 0.5*p1*(1-p1)*(HB - HA)
                ex = g_p1 + p1*(1-p1)*cd
                if cd < min_cross_rle:
                    min_cross_rle = cd
                    worst_cross = (n, len(fam), rle, cd, ex, p1, HA, HB, reach)
                if ex < min_extra_rle:
                    min_extra_rle = ex
                    worst_extra = (n, len(fam), rle, cd, ex, p1, HA, HB, reach)

print(f"min Delta(U(P); rle)   = {min_delta_rle:.8f}")
print(f"min cross_diff (rle)   = {min_cross_rle:.8f}")
print(f"min total_extra (rle)  = {min_extra_rle:.8f}")
if worst_cross and worst_cross[3] < -1e-9:
    print("  WORST cross_diff:", worst_cross[:8])
if worst_extra and worst_extra[4] < -1e-9:
    print("  WORST total_extra:", worst_extra[:8])

print("\n=== TEST 2: Adversarial Increasing Reweighting f on U(Q) (Chains & Posets)! ===")
# Test Q = chain of length k (k=2,3,4,5,6), and Q = Boolean cube 2^k, and random posets,
# optimizing over ALL increasing positive weights f(U) (i.e. f(U) <= f(V) whenever U subseteq V)!
for name, n, reach in [
    ("Chain k=2", 2, [0b11, 0b10]),
    ("Chain k=3", 3, [0b111, 0b110, 0b100]),
    ("Chain k=4", 4, [0b1111, 0b1110, 0b1100, 0b1000]),
    ("Chain k=5", 5, [0b11111, 0b11110, 0b11100, 0b11000, 0b10000]),
    ("Cube k=3", 3, [0b001, 0b010, 0b100]),
    ("V-poset (0<1, 0<2)", 3, [0b111, 0b010, 0b100]),
    ("Lambda-poset (0<2, 1<2)", 3, [0b101, 0b110, 0b100]),
    ("Diamond (0<1,2<3)", 4, [0b1111, 0b1010, 0b1100, 0b1000]),
]:
    fam = uc_closure(reach)
    m = len(fam)
    # reverse linear extension: n-1, n-2, ..., 0
    rle = list(range(n-1, -1, -1))
    wX, pX, HX = compute_wp_weighted(fam, [1.0/m]*m, rle)

    # Parameterize increasing f on fam: for each U in fam, let delta_U = exp(z_U) > 0,
    # and f(U) = sum_{V subseteq U} delta_V! (Every increasing positive function? Actually every Möbius-positive;
    # for general increasing f, use linear constraints or softmax over chains/antichains.
    # For chains, f(U_0) <= f(U_1) <= ... is EXACTLY cumulative sum of exp(z_j)!)
    # For general poset, use f(U) = max_{V subseteq U} ... or just random increasing f via iterative max!
    min_cd = 1e9
    best_f = None
    # First: for chains, exact optimization via Nelder-Mead / Powell
    is_chain = name.startswith("Chain")
    if is_chain:
        def obj(z):
            diffs = np.exp(np.clip(z, -20, 20))
            f = np.cumsum(diffs)
            wt = f / np.sum(f)
            wY, pY, HY = compute_wp_weighted(fam, wt, rle)
            return sum(wX[i]*pY[i] + wY[i]*pX[i] for i in rle) - HX
        for s in range(15):
            z0 = np.random.randn(m) * 3.0
            res = minimize(obj, z0, method='Powell')
            if res.fun < min_cd:
                min_cd = res.fun
                diffs = np.exp(np.clip(res.x, -20, 20))
                best_f = diffs.cumsum() / diffs.cumsum().sum()
    else:
        # Random increasing f (500 trials) + sharp step functions (indicator of upsets of U(Q)!)
        # Note: extreme rays of the cone of increasing non-negative functions on U(Q) are
        # indicator functions of upsets of the distributive lattice U(Q)!
        for trial in range(400):
            # generate random increasing f: assign random values then propagate max upwards
            vals = np.exp(np.random.randn(m) * random.choice([1.0, 3.0, 8.0]))
            f = vals.copy()
            for i in range(m):
                for j in range(m):
                    if (fam[j] & fam[i]) == fam[j]: # fam[j] subseteq fam[i]
                        if f[j] > f[i]:
                            f[i] = f[j]
            wt = f / np.sum(f)
            wY, pY, HY = compute_wp_weighted(fam, wt, rle)
            cd = sum(wX[i]*pY[i] + wY[i]*pX[i] for i in rle) - HX
            if cd < min_cd:
                min_cd = cd
                best_f = wt
        # Also test f = 1 + M * 1_{U >= U0} for every U0 in fam and M in [1, 10, 100, 1e5]
        for u0 in fam:
            for M in [0.5, 2.0, 10.0, 100.0, 1e4]:
                f = np.array([1.0 + (M if (u & u0) == u0 else 0.0) for u in fam])
                wt = f / np.sum(f)
                wY, pY, HY = compute_wp_weighted(fam, wt, rle)
                cd = sum(wX[i]*pY[i] + wY[i]*pX[i] for i in rle) - HX
                if cd < min_cd:
                    min_cd = cd
                    best_f = wt
    print(f"  {name:24s}: min cross_diff = {min_cd:+.8f}")
