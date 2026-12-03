import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def compute_R_weighted(sets_arr, weights, perm):
    """Exact R(F, perm) = sum_k E[(1-X_k) h(X_k)] / H(F) for weighted family."""
    # sets_arr: (M, n) binary array; weights: (M,) summing to 1
    M, n = sets_arr.shape
    # Total entropy H(F) = -sum w log2 w
    wpos = weights[weights > 1e-15]
    H_F = float(-np.sum(wpos * np.log2(wpos)))
    if H_F < 1e-12:
        return 0.0, 0.0, 0.0
    p = weights @ sets_arr
    pmax = float(np.max(p))
    # Group by prefix along perm
    groups = [np.arange(M)]
    num = 0.0
    H_check = 0.0
    for idx in perm:
        next_groups = []
        for g in groups:
            wg = weights[g]
            W = float(np.sum(wg))
            if W <= 1e-15:
                continue
            col = sets_arr[g, idx]
            w1 = float(np.sum(wg[col == 1]))
            x = w1 / W
            hx = float(h(x))
            H_check += W * hx
            num += W * (1.0 - x) * hx
            g0 = g[col == 0]
            g1 = g[col == 1]
            if len(g0) > 0:
                next_groups.append(g0)
            if len(g1) > 0:
                next_groups.append(g1)
        groups = next_groups
    return num / H_check, pmax, H_check

def check_uc(sets_arr):
    S = set(tuple(row) for row in sets_arr)
    arr = np.array(list(S), dtype=np.int8)
    for i in range(len(arr)):
        for j in range(i, len(arr)):
            u = tuple(np.maximum(arr[i], arr[j]))
            if u not in S:
                return False
    return True

print("=== TRYING TO KILL R(F, pi) <= 1 - c42 = 0.617115 ON REAL UC FAMILIES ===")

# Construction 1: G_{T, K} (Co-Chain + Boolean Cube)
# Elements: T chain elements + K cube elements.
# Sets:
#   - For t = 0..T-1: chain prefix {0..t-1} with ALL-0 on cube? Wait: to be UC:
#     Take Chain(T) on bits 0..T-1: c_t = 1^t 0^{T-t} for t=0..T.
#     Wait: in G_{T,K}, if ANY chain bit is 1, or if cube is nonempty...
#     Recall exact G_{T,K} from earlier:
#       S_top = {all 1 on T chain bits} x {all 2^K subsets of cube}? No, that gives p_chain > 1/2.
#       To get p_max -> 1/2:
#       Sets = { (c_t, 0^K) : t=0..T } U { (1^T, b) : b in {0,1}^K }? Then p_0 = (T + 2^K)/(T + 2^K) ~ 1!
#       Instead, LOWER chain:
#       Sets = { (0^T, b) : b in {0,1}^K } U { (c_t, 1^K) : t=1..T }!
#       Let's check UC! Union of (0^T, b) and (c_t, 1^K) is (c_t, 1^K) IN F!
#       And p_cube = (2^{K-1} + T)/(2^K + T) -> 0.50 as 2^K >> T, OR if T = 2^K:
#       Wait: p_chain_1 = T / (2^K + T). If T = 2^K, p_chain_1 = 0.50, p_cube = 3/4.
#       If T = 2^{K-1}, p_cube = (2^{K-1}+2^{K-1})/(2^K+2^{K-1}) = 2/3.
#       Even better: make cube bits have p = 0.50 by taking TWO disjoint copies or putting chain on top of empty!
for T in [4, 8, 16, 32]:
    for K in [3, 5, 7]:
        # Family A: { (0^T, b) : b in {0,1}^K } U { (c_t, 1^K) : t=1..T }
        rows = []
        for b in range(1 << K):
            r = [0]*T + [(b >> j) & 1 for j in range(K)]
            rows.append(r)
        for t in range(1, T + 1):
            r = [1]*t + [0]*(T - t) + [1]*K
            rows.append(r)
        arr = np.array(rows, dtype=np.int8)
        w = np.ones(len(arr)) / len(arr)
        p = w @ arr
        # Orders: chain asc (T-1..0) then cube; chain desc (0..T-1) then cube; cube then chain asc; cube then chain desc
        n = T + K
        orders = {
            "ch_asc+cube": list(range(T-1, -1, -1)) + list(range(T, n)),
            "ch_desc+cube": list(range(T)) + list(range(T, n)),
            "cube+ch_asc": list(range(T, n)) + list(range(T-1, -1, -1)),
            "cube+ch_desc": list(range(T, n)) + list(range(T)),
        }
        res = {k: compute_R_weighted(arr, w, perm)[0] for k, perm in orders.items()}
        pmax = float(np.max(p))
        if T in (8, 32) and K in (3, 7):
            print(f"FamA (T={T:2d}, K={K}) pmax={pmax:.4f} | " +
                  " ".join(f"{k}={v:.4f}" for k, v in res.items()))

# Construction 2: REAL UC family with p_max = 0.50 AND a huge Chain(T) embedded!
# Wait: how do you embed a Chain(T) in a UC family while keeping p_max <= 0.50?
# Take Family B: on T+1 bits (or T + K bits):
# Suppose we take the union-closure of:
#   - Chain(T) on bits 0..T-1 (weight alpha, wait: if unweighted, add 2^K copies of 0^T? No, need distinct sets!)
#   - Distinct sets with 0^T on chain bits: { (0^T, b) : b in F_0 } where F_0 is a UC family with 1^K in F_0,
#     AND for every chain element c_t (t=1..T), attach (c_t, 1^K)!
#   - Wait: to keep p(cube bits) <= 0.50, we need p_{F_0}(cube) < 0.50 — IMPOSSIBLE if Frankl holds for F_0!
#   - WAIT A SECOND! What if we use TWO disjoint cubes?! No, union of (0^T, b, 0) and (c_t, 1^K, 0) works,
#     Wait: if we have (0^T, b) for b in {0,1}^K (with weights? or unweighted), p_cube(F_0) = 0.50, so adding (c_t, 1^K)
#     pushes p_cube to (2^{K-1} + T)/(2^K + T) > 0.50!
#   - WAIT: CAN we keep p_max = 0.50 by making F_0 = { subsets of [K] of size >= 1 }? No that raises p_cube.
#     What about F_0 = {emptyset, {1}, {2}, ..., {K}}? Not UC!
#     What about F_0 = {A subset [K] : A = emptyset or ...}? Wait: by Frankl on F_0, max_j p_{F_0}(j) >= 0.50!
#     WAIT A MINUTE!! What if we put the Chain on bits 0..T-1 with EMPTY intersection with F_0, i.e. DIRECT PRODUCT?!
#     Wait: in Direct Product F1 x F2, p_max = max(p_max(F1), p_max(F2))!
#     If F1 = Chain(T), p_max(F1) = T/(T+1) -> 1!
#     SO YOU CAN'T PUT A CHAIN WITH p_max <= 0.50 BY DIRECT PRODUCT!
#   - WHAT ABOUT A *LOWER-HALF* CHAIN (i.e. empty set + chain of length T, padded by M copies of... wait:
#     how can you pad empty set in a UC family without raising p_max? By taking a FAMILY of chains or a
#     CO-SINGLETON TOP CAP!)

# Construction 3: Co-Singleton Top Cap (sets of size >= n-1, plus emptyset, or upper layers of 2^[n] + emptyset)
print("\n--- Construction 3: Upper-k layers + emptyset (and Co-Singleton Top Cap) ---")
for n in [6, 8, 10, 12]:
    # F = {emptyset} U {A : |A| >= k}
    for k in range(1, n):
        from itertools import combinations
        rows = [[0]*n]
        for sz in range(k, n + 1):
            for comb in combinations(range(n), sz):
                r = [0]*n
                for c in comb: r[c] = 1
                rows.append(r)
        arr = np.array(rows, dtype=np.int8)
        # Try unweighted AND weighted (giving big weight to emptyset to push pmax down!)
        # Wait: giving weight to emptyset is a valid WEIGHTED UC family (Frankl fails for weighted?
        # YES! Wait: for weighted UC, is Frankl even true? NO! Putting weight 0.99 on emptyset makes p_i = 0.01!
        # Wait: in UNWEIGHTED UC, you can't repeat emptyset! Every set in F is DISTINCT!)
        w = np.ones(len(arr)) / len(arr)
        R, pmax, H = compute_R_weighted(arr, w, list(range(n)))
        if k in (n-2, n-1) or abs(pmax - 0.5) < 0.15:
            print(f"UpperLayer(n={n:2d}, k={k:2d}) |F|={len(arr):4d} pmax={pmax:.4f} R={R:.5f}")

# Construction 4: Disjoint Union of m Chains + 1^N?
# Wait: F = {emptyset} U {chain_1} U ... U {chain_m} U {all pairwise unions}?
# Wait: if you take union-closure of m chains of length T, that's just Chain(T)^m (direct product)!
# What about: F = {emptyset} U {c_{i,t} for i=1..m, t=1..T} U {1^{mT}}?
# CHECK UC: union of c_{i,t} and c_{j,s} (i != j) must be in F! So if we just force union of different chains = 1^{mT}?
# Wait: we can't "force" union to be 1^{mT} in sets — union of two disjoint sets is their union, NOT 1^{mT}!
# UNLESS we represent them as sets whose union IS 1^{mT}, i.e., COMPLEMENTS of disjoint subsets!
# BINGO!! DUAL / CO-CHAIN CONSTRUCTION!!
# Take m disjoint blocks of size T. On block i, let B_{i, t} = ALL elements EXCEPT {t elements of block i}!
# Wait: union of B_{i, t} (t >= 1) and B_{j, s} (j != i) IS 1^{mT}!!
# Check: B_{i,t} has 1 everywhere outside block i, and T-t ones inside block i.
# So union of B_{i,t} and B_{j,s} for i != j has 1 everywhere = 1^{mT}!!
# And union of B_{i,t} and B_{i,s} is B_{i, min(t,s)}!!
# AND we can ALSO include emptyset!!
# WAIT A SECOND! What is p_j for this family?!
# Almost all sets have 1 on block i, so p_j is HUGE (close to 1)!
print("\n--- Construction 4: Dual Star of m Co-Chains + emptyset (exact UC!) ---")
for m in [2, 4, 8]:
    for T in [3, 6]:
        n = m * T
        rows = [[0]*n, [1]*n]
        for i in range(m):
            for t in range(1, T + 1):
                r = [1]*n
                for u in range(t):
                    r[i*T + u] = 0
                rows.append(r)
        arr = np.array(rows, dtype=np.int8)
        w = np.ones(len(arr)) / len(arr)
        p = w @ arr
        perm_asc = list(np.argsort(p))
        perm_desc = list(np.argsort(-p))
        R_asc, pmax, _ = compute_R_weighted(arr, w, perm_asc)
        R_desc, _, _ = compute_R_weighted(arr, w, perm_desc)
        print(f"CoChainStar(m={m}, T={T}) |F|={len(arr):3d} pmax={pmax:.4f} R_asc={R_asc:.5f} R_desc={R_desc:.5f} min={min(R_asc,R_desc):.5f} avg={0.5*(R_asc+R_desc):.5f}")

# Construction 5: HOW CAN WE MAKE R(F, pi) > 0.617115 WITH p_max <= 0.50?!
# Wait: in a UC family with p_max <= 0.50 (or close to 0.50), try a tree of blocks or
# F = {A : A subset of [K] of size >= 1? no}
# Wait: what about the FAMOUS near-tight Frankl families (p_max = 0.50)?
# 1) F = {A subset [n] : |A cap {1,2,3}| >= 2} U {emptyset}? Check UC: yes!
# 2) F = {emptyset} U upper-set generated by edges of K_m (or complete r-uniform hypergraph)
# 3) F = union-closure of a small set of generators where p_max = 0.50, specifically trying to
#    make a HUGE chain of conditional probabilities x_k << 0.50!
# Wait: how can X_k be small (<< 0.50) along a permutation pi while p_max <= 0.50?!
# Take a 2-step family:
#   Step 1: reveal a coordinate (or block) with small p, OR reveal a block where ONE outcome (prob q)
#           forces ALL remaining bits to 1 (h = 0), and the OTHER outcome (prob 1-q) has remaining bits
#           forming a UC family F_0 with small conditional probabilities!
#   WAIT A SECOND!!
#   IF remaining bits form a UC family F_0, can F_0 have ALL conditional probabilities << 0.50?!
#   YES!! If F_0 ITSELF is Chain(T) in REVERSE order (T, T-1, ..., 1)!!
#   HOLD EVERYTHING!!
#   WAIT: If F_0 = Chain(T), then inside F_0, p_1(F_0) = T/(T+1) -> 1!
#   So in the WHOLE family F = { (0^K, c_t) : t=0..T } U { (b, 1^T) : b in {0,1}^K \ {0} }?
#   NO, that makes p(chain bit 1) = (T + 2^K - 1)/(T + 2^K) -> 1!
#   To keep p(chain bit 1) <= 0.50, we MUST have at least half the sets have chain bit 1 = 0!
#   HOW?! Put chain bit 1 = 0 on the OTHER branch!
#   Branch 0 (bit s = 0): F_0 = Chain(T) on bits 1..T!
#   Branch 1 (bit s = 1): ALL 0 on bits 1..T? NO, union of (0, c_t) and (1, 0^T) MUST include (1, c_t)!!
#   Wait: if (1, c_t) is in F, then bit 1 STILL has p >= T/(T+1)!!
#   WHAT IF Branch 1 has a DIFFERENT chain? No, union of (0, c_t) and (1, d) STILL has 1 on bit 1 whenever c_t has 1 on bit 1!
#   WAIT A SECOND!! Let's test if ANY unweighted UC family can have p_max = 0.50 AND R(F, pi) > 0.50!
#   Wait: earlier we tested 163 Frankl-tight families on n <= 8 and got max R = 0.500000!
#   WHAT ABOUT a UC family with p_max = 0.5000 on n = 10..20, like:
#   F = {A subset [n] : A = emptyset OR |A| >= k} — wait, for k = n/2 + 1, p < 0.50? No, for k = n/2 + 1,
#   let's check! If F = {emptyset} U {A : |A| >= k}, for n = 10, k = 6:
#   sum_{j=6}^{10} C(10, j) = 210+120+45+10+1 = 386, plus emptyset = 387.
#   Sets containing elem 1: sum_{j=5}^{9} C(9, j) = 126+84+36+9+1 = 256.
#   p_1 = 256 / 387 = 0.6615 > 0.50!
#   What about F = {A subset [n] : A in F_1 or ...} — what unweighted UC families have p_max EXACTLY 0.50?
#   E.g. F = 2^{[n]} (all subsets): p_max = 0.50, R = 0.50.
#   E.g. F = {A : 1 in A => 2 in A} (a poset filter / downset, i.e., distributive lattice!):
#   WAIT A SECOND!! TEST DISTRIBUTIVE LATTICES (posets with p_max <= 0.50 — Wait: by Kleitman/Frankl,
#   every distributive lattice has p_max >= 0.50, and a poset of pairs has p_max = 0.50? No, for chain of len 2
#   {00, 10, 11}, p = (2/3, 1/3)!).
#   Wait: what about a 3-element generating family { {1,2}, {2,3}, {1,3} } U {emptyset} -> F = {000, 110, 101, 011, 111}, p = 3/5 = 0.60!
#   Wait: what about the Frankl-tight family on 3 elements: {000, 100, 110, 101, 111}? No, p_1 = 4/5.
#   Frankl-tight families with p_max = 0.50 are ALWAYS isomorphic to a Boolean cube 2^{[k]} times something? NO!
#   Wait: F = {000, 100, 010, 110, 111}? |F|=5, p=(3/5, 3/5, 1/5).
#   F = {000, 100, 010, 001, 110, 101, 011, 111} -> 2^3.
#   What about F = {emptyset, {1,2}, {3,4}, {1,2,3,4}} -> Boolean cube with twins!
#   What about NON-boolean Frankl-tight families (like Poonen's / Bruhn-Schaudt's Frankl-tight families, e.g.
#   F = {A subset [4] : A = emptyset or ...} with p_max = 0.50)?
#   Wait: take a bipartite/hypergraph union-closed family! E.g. F = {emptyset, {1}, {2}, {1,2}, ...}
#   Let's check ALL non-boolean Frankl-tight UC families we can build + check R(F, pi) on random large n=12..16!
print("\n--- Construction 5: Testing non-boolean UC families & weighted UC with pmax <= 0.55 ---")
# Wait: Take F on n=10: take 3-element blocks or twin-free UC families generated by k-sets!
rng = np.random.default_rng(42)
best_R_50 = 0.0
best_R_55 = 0.0
best_R_60 = 0.0
best_avg_all = 0.0
best_min_all = 0.0
for trial in range(400):
    n = int(rng.integers(5, 11))
    # Generate random union-closed family by closing 3..6 random generators (plus emptyset)
    m_gen = int(rng.integers(3, 7))
    gens = set()
    gens.add(0)
    for _ in range(m_gen):
        g = int(rng.integers(1, 1 << n))
        gens.add(g)
    # Close under bitwise OR
    F = set(gens)
    changed = True
    while changed and len(F) <= 256:
        changed = False
        lst = list(F)
        new_elems = set()
        for i in range(len(lst)):
            for j in range(i, len(lst)):
                u = lst[i] | lst[j]
                if u not in F:
                    new_elems.add(u)
        if new_elems:
            F |= new_elems
            changed = True
    if len(F) < 4 or len(F) > 256:
        continue
    lst = sorted(F)
    arr = np.array([[(x >> j) & 1 for j in range(n)] for x in lst], dtype=np.int8)
    # remove all-zero columns
    keep = np.sum(arr, axis=0) > 0
    arr = arr[:, keep]
    if arr.shape[1] < 2:
        continue
    nn = arr.shape[1]
    w = np.ones(len(arr)) / len(arr)
    p = w @ arr
    pmax = float(np.max(p))
    # test ascending p, descending p, and 3 random perms
    p_asc = list(np.argsort(p))
    p_desc = list(np.argsort(-p))
    R_asc = compute_R_weighted(arr, w, p_asc)[0]
    R_desc = compute_R_weighted(arr, w, p_desc)[0]
    best_min_all = max(best_min_all, min(R_asc, R_desc))
    best_avg_all = max(best_avg_all, 0.5 * (R_asc + R_desc))
    for perm in [p_asc, p_desc, list(rng.permutation(nn))]:
        R = compute_R_weighted(arr, w, perm)[0]
        if pmax <= 0.5001:
            best_R_50 = max(best_R_50, R)
        if pmax <= 0.55:
            best_R_55 = max(best_R_55, R)
        if pmax <= 0.60:
            best_R_60 = max(best_R_60, R)

print(f"400 random UC families (n=5..10, |F|<=256):")
print(f"  max R (pmax <= 0.50): {best_R_50:.6f}")
print(f"  max R (pmax <= 0.55): {best_R_55:.6f}")
print(f"  max R (pmax <= 0.60): {best_R_60:.6f}")
print(f"  max min(R_asc, R_desc) ALL pmax: {best_min_all:.6f}")
print(f"  max avg(R_asc, R_desc) ALL pmax: {best_avg_all:.6f}")
