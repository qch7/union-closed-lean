import math, random, numpy as np

def R_self_from_sets(elems):
    N = len(elems)
    H = math.log2(N)
    tot = 0.0
    for b in elems:
        counts = {}
        for a in elems:
            u = a | b
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    return 1.0 - (tot / N) / H

def R_self_from_join_table(J):
    N = J.shape[0]
    H = math.log2(N)
    tot = 0.0
    for b in range(N):
        _, cnts = np.unique(J[:, b], return_counts=True)
        ps = cnts / N
        tot += -float(np.sum(ps * np.log2(ps)))
    return 1.0 - (tot / N) / H

def close_uc(gens, cap=512):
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

# ==============================================================================
# 1. EXACT COMPUTATION FOR ARBITRARY VERTICAL STACK OF CUBES Q_{k_1} < Q_{k_2} < ... < Q_{k_r}
#    (Fast O(r^2) exact formula -- allows HUGE N = 2^100!!)
# ==============================================================================
print("=== 1. VERTICAL STACK OF CUBES Q_{k_1} < Q_{k_2} < ... < Q_{k_r} (EXACT FORMULA!) ===")
def R_self_cube_stack(ks):
    # Each block i has size 2^{k_i} (or arbitrary power, even continuous log-sizes!).
    # Exact H(A v B | B in Q_j):
    #   For a given B in Q_j with |B| = w (0..k_j, prob C(k_j, w)/2^{k_j}):
    #   - A in Q_i (i < j): A v B = B -> mass M_{<j}/N goes to atom B!
    #   - A in Q_j: A v B = B U A_j -> mass 2^w / N goes to atom B (when A_j subset B!),
    #     and for each of the (2^{k_j - w} - 1) other supersets of B in Q_j, mass 2^w / N!
    #   - A in Q_i (i > j): A v B = A -> each of the M_{>j} elements gets mass 1/N!
    # Wait: even simpler! Let sizes be m_i = 2^{k_i}, N = sum m_i.
    # For fixed b in Q_j of Hamming weight w:
    #   atom b gets mass (M_{<j} + 2^w) / N
    #   (2^{k_j - w} - 1) atoms in Q_j get mass 2^w / N
    #   M_{>j} atoms above Q_j get mass 1 / N
    ms = [2**k for k in ks]
    N = sum(ms)
    H = math.log2(N)
    tot_Hcond = 0.0
    pref = 0
    for j, k in enumerate(ks):
        m = ms[j]
        above = N - pref - m
        # Exact average over w = 0..k with binomial weights C(k, w) / 2^k
        h_j = 0.0
        for w in range(k + 1):
            prob_w = math.comb(k, w) / m
            p_b = (pref + (1 << w)) / N
            h_w = -p_b * math.log2(p_b)
            n_other = (1 << (k - w)) - 1
            if n_other > 0:
                p_o = (1 << w) / N
                h_w += n_other * (-p_o * math.log2(p_o))
            if above > 0:
                h_w += above * (-(1.0 / N) * math.log2(1.0 / N))
            h_j += prob_w * h_w
        tot_Hcond += (m / N) * h_j
        pref += m
    return 1.0 - tot_Hcond / H

# Check decreasing stacks, increasing stacks, geometric stacks, random stacks!
best_stack = 9.0; wit_stack = None
rng = random.Random(2026)

# Single chain of length L = stack of L cubes of dim 0!
for L in [10, 15, 18, 20, 25, 50, 100]:
    r = R_self_cube_stack([0]*L)
    if r < best_stack: best_stack = r; wit_stack = (f"chain_{L}", r)

# Increasing stacks: [0]*a + [1]*b + [2]*c + ...
for ks in [
    [0, 1, 2, 3, 4],
    [0, 1, 2, 3, 4, 5, 6],
    [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    [0]*10 + [3],
    [0]*20 + [4],
    [0]*5 + [1]*5 + [2]*5 + [3]*5,
    [0]*3 + [2]*3 + [4]*3 + [6]*3,
    [1, 2, 3, 4, 5, 6, 7, 8],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [0, 2, 4, 6, 8, 10],
    [0, 3, 6, 9, 12],
    [0, 5, 10, 15, 20],
]:
    r = R_self_cube_stack(ks)
    print(f"  Stack {ks[:8]}{'...' if len(ks)>8 else ''} (len={len(ks)}): R_self = {r:.6f}")
    if r < best_stack: best_stack = r; wit_stack = (ks, r)

# SA over stacks of cubes (lengths 2..40, dims 0..25)!
for restart in range(20):
    ks = sorted([rng.randint(0, 15) for _ in range(rng.randint(4, 30))])
    cur = R_self_cube_stack(ks)
    if cur < best_stack: best_stack = cur; wit_stack = (list(ks), cur)
    for s in range(400):
        T = 0.01 * (0.01 ** (s / 400))
        nks = list(ks)
        op = rng.random()
        if op < 0.4:
            i = rng.randint(0, len(nks)-1)
            nks[i] = max(0, min(25, nks[i] + rng.choice([-2, -1, 1, 2])))
        elif op < 0.7 and len(nks) < 50:
            nks.insert(rng.randint(0, len(nks)), rng.randint(0, 20))
        elif len(nks) > 2:
            nks.pop(rng.randint(0, len(nks)-1))
        nv = R_self_cube_stack(nks)
        if nv < best_stack: best_stack = nv; wit_stack = (list(nks), nv)
        if nv < cur or rng.random() < math.exp((cur - nv) / max(T, 1e-9)):
            ks = nks; cur = nv

print(f"  >>> SA MIN over ALL cube stacks = {best_stack:.6f} | ks={wit_stack[0][:25]}")

# ==============================================================================
# 2. CHECK ARBITRARY WEIGHTED POSITIONS IN A LINEAR ORDER (i.e. NON-UNIFORM CHAIN!)
#    Wait: A chain of length N with weights? No, our distribution is UNIFORM on L!
#    Wait: What about a STACK OF ARBITRARY JOIN-SEMILATTICES?
#    Suppose we take a GEOMETRIC STACK of cubes: k_i = i * d for i = 0, 1, ..., m!
#    WAIT A SECOND! Check k_i = 0, d, 2d, ..., m*d as d -> infinity and m -> infinity!!
# ==============================================================================
print("\n=== 2. GEOMETRIC STACK OF CUBES k_i = i*d ===")
for d in [1, 2, 3, 5, 10]:
    for m in [2, 5, 10, 20]:
        if m * d > 100: continue
        ks = [i * d for i in range(m + 1)]
        r = R_self_cube_stack(ks)
        print(f"  d={d:2d}, m={m:2d} (max_k={m*d:3d}): R_self = {r:.6f}")

# ==============================================================================
# 3. GENERAL ABSTRACT FINITE JOIN-SEMILATTICE / DISTRIBUTIVE LATTICE SA (N up to 200!)
#    Test:
#    A) Heavy SA over general UC families on n = 6, 8, 10, 12, 14 (cap=256)
#    B) Heavy SA over POSET IDEALS (distributive lattices!) on n = 8, 10, 12, 15 (cap=256)
#    C) Subspace lattice of F_2^d, Partition lattice of [5], Divisibility lattice!
# ==============================================================================
print("\n=== 3. GENERAL UC & DISTRIBUTIVE LATTICE SA ATTACK ON R_self ===")
best_uc = 9.0; wit_uc = None
for n in [6, 8, 10, 12]:
    for r in range(15):
        gens = [0] + rng.sample(range(1, 1 << n), rng.randint(3, min(10, n + 2)))
        fam = close_uc(gens, cap=180)
        if fam is None or len(fam) < 3: continue
        cur = R_self_from_sets(fam)
        if cur < best_uc: best_uc = cur; wit_uc = (n, len(fam), cur)
        for s in range(160):
            T = 0.015 * (0.01 ** (s / 160))
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 14:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                ng.pop(rng.randint(1, len(ng) - 1))
            else:
                idx = rng.randint(1, len(ng) - 1)
                nx = ng[idx] ^ (1 << rng.randint(0, n - 1))
                if nx > 0 and nx not in ng: ng[idx] = nx
            nfam = close_uc(ng, cap=180)
            if nfam is None or len(nfam) < 3: continue
            nv = R_self_from_sets(nfam)
            if nv < best_uc: best_uc = nv; wit_uc = (n, len(nfam), nv)
            if nv < cur or rng.random() < math.exp((cur - nv) / max(T, 1e-9)):
                gens = ng; fam = nfam; cur = nv
print(f"  General UC SA (n=6..12, |F|<=180): MIN R_self = {best_uc:.6f} | wit={wit_uc}")

# Poset ideals (distributive lattices) SA!
def poset_ideals_from_adj(n, adj, cap=256):
    # adj is upper-triangular bool matrix (u < v)
    reach = [1 << u for u in range(n)]
    for u in range(n - 1, -1, -1):
        for v in range(u + 1, n):
            if adj[u][v]: reach[u] |= reach[v]
    return close_uc([0] + reach, cap=cap)

best_poset = 9.0; wit_poset = None
for n in [8, 10, 12, 14]:
    for r in range(15):
        p = rng.uniform(0.25, 0.75)
        adj = [[1 if (j > i and rng.random() < p) else 0 for j in range(n)] for i in range(n)]
        fam = poset_ideals_from_adj(n, adj, cap=200)
        if fam is None or len(fam) < 4: continue
        cur = R_self_from_sets(fam)
        if cur < best_poset: best_poset = cur; wit_poset = (n, len(fam), cur)
        for s in range(180):
            T = 0.015 * (0.01 ** (s / 180))
            u = rng.randint(0, n - 2); v = rng.randint(u + 1, n - 1)
            adj[u][v] ^= 1
            nfam = poset_ideals_from_adj(n, adj, cap=200)
            if nfam is None or len(nfam) < 4:
                adj[u][v] ^= 1; continue
            nv = R_self_from_sets(nfam)
            if nv < best_poset: best_poset = nv; wit_poset = (n, len(nfam), nv)
            if nv < cur or rng.random() < math.exp((cur - nv) / max(T, 1e-9)):
                fam = nfam; cur = nv
            else:
                adj[u][v] ^= 1
print(f"  Distributive Lattice SA (n=8..14, |L|<=200): MIN R_self = {best_poset:.6f} | wit={wit_poset}")

# Check ALL-SUBSETS-OF-SIZE >= k (symmetric upsets) & <= k (no, <=k not UC!)
# Check Young's lattice (partitions inside a x b box = ideals of a x b grid poset!)
print("\n=== 4. YOUNG'S LATTICE (PARTITIONS IN a x b BOX) ===")
for a, b in [(2,2), (2,4), (3,3), (3,4), (3,5), (4,4), (2,8), (2,12)]:
    # Ideals of a x b grid = monotonic sequences 0 <= x_1 <= ... <= x_a <= b
    # Represent as bitmasks of length a*b
    n = a * b
    adj = [[0]*n for _ in range(n)]
    for i in range(a):
        for j in range(b):
            u = i*b + j
            if i + 1 < a: adj[u][(i+1)*b + j] = 1
            if j + 1 < b: adj[u][i*b + (j+1)] = 1
    fam = poset_ideals_from_adj(n, adj, cap=600)
    if fam:
        print(f"  Grid {a}x{b} (|L|={len(fam):3d}): R_self = {R_self_from_sets(fam):.6f}")
