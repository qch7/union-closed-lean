import math, random, numpy as np

def R_self_from_join_table(J):
    # J is (N, N) int array where J[a, b] = a join b
    N = J.shape[0]
    H = math.log2(N)
    tot = 0.0
    for b in range(N):
        vals, cnts = np.unique(J[:, b], return_counts=True)
        ps = cnts / N
        tot += -float(np.sum(ps * np.log2(ps)))
    return 1.0 - (tot / N) / H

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

print("=== TESTING R_self(L) = 1 - H(A v B | B)/H(A) ON EXTREME JOIN-SEMILATTICES ===")

# 1. Upright trees (every node has 1 parent ABOVE it -> join = LCA! Wait: root at TOP!)
#    Wait: in a rooted tree with root at TOP (1_hat), x v y = LCA(x, y)!
#    Check complete d-ary trees of height h (root = top)!
def make_tree_lattice(branch, height):
    # nodes 0..N-1, parent of i (i>0) is (i-1)//branch; add bottom 0_hat? Both with and without 0_hat!
    N = sum(branch**k for k in range(height + 1))
    parent = [-1] * N
    depth = [0] * N
    for i in range(1, N):
        parent[i] = (i - 1) // branch
        depth[i] = depth[parent[i]] + 1
    J = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        for b in range(N):
            u, v = a, b
            while depth[u] > depth[v]: u = parent[u]
            while depth[v] > depth[u]: v = parent[v]
            while u != v: u = parent[u]; v = parent[v]
            J[a, b] = u
    return J

for branch in [2, 3, 5]:
    for h in [2, 3, 4, 5]:
        N = sum(branch**k for k in range(h + 1))
        if N > 400: continue
        J = make_tree_lattice(branch, h)
        print(f"  Upright {branch}-ary tree h={h} (N={N:3d}): R_self = {R_self_from_join_table(J):.6f}")

# 2. Inverted trees (root = bottom, plus a TOP element 1_hat! Every non-comparable pair joins to 1_hat!)
def make_inverted_tree_lattice(branch, height):
    # nodes 0..M-1 (0=bottom, parent=(i-1)//branch), plus node M = TOP!
    M = sum(branch**k for k in range(height + 1))
    N = M + 1
    TOP = M
    parent = [-1] * M
    anc = [set() for _ in range(M)]
    for i in range(M):
        if i > 0: parent[i] = (i - 1) // branch
        u = i
        while u != -1:
            anc[i].add(u); u = parent[u]
    J = np.full((N, N), TOP, dtype=np.int32)
    for a in range(M):
        for b in range(M):
            if a in anc[b]: J[a, b] = b
            elif b in anc[a]: J[a, b] = a
    return J

for branch in [2, 3, 5]:
    for h in [2, 3, 4]:
        M = sum(branch**k for k in range(h + 1))
        if M > 300: continue
        J = make_inverted_tree_lattice(branch, h)
        print(f"  Inverted {branch}-ary tree + TOP h={h} (N={M+1:3d}): R_self = {R_self_from_join_table(J):.6f}")

# 3. Skewed chains of cubes / chains of antichains / broom lattices (chain of length L BELOW or ABOVE an antichain of size K!)
print("\n=== BROOM LATTICES (Chain C_L + Antichain A_K) ===")
def make_broom_below(L, K):
    # Chain 0 < 1 < ... < L-1 BELOW antichain L..L+K-1, plus TOP = L+K
    N = L + K + 1; TOP = L + K
    J = np.full((N, N), TOP, dtype=np.int32)
    for a in range(N):
        for b in range(N):
            if a == TOP or b == TOP: J[a, b] = TOP
            elif a < L and b < L: J[a, b] = max(a, b)
            elif a < L and b >= L: J[a, b] = b
            elif b < L and a >= L: J[a, b] = a
            elif a == b: J[a, b] = a
            else: J[a, b] = TOP
    return J

def make_broom_above(K, L):
    # Antichain 0..K-1 BELOW chain K < K+1 < ... < K+L-1 (pairwise joins of antichain = K!)
    N = K + L
    J = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        for b in range(N):
            if a >= K and b >= K: J[a, b] = max(a, b)
            elif a >= K and b < K: J[a, b] = a
            elif b >= K and a < K: J[a, b] = b
            elif a == b: J[a, b] = a
            else: J[a, b] = K
    return J

min_bb = 9.0; wit_bb = None
for L in [2, 5, 10, 20, 40, 80]:
    for K in [2, 5, 10, 20, 40, 80, 160]:
        r1 = R_self_from_join_table(make_broom_below(L, K))
        if r1 < min_bb: min_bb = r1; wit_bb = ("chain_below", L, K, r1)
        r2 = R_self_from_join_table(make_broom_above(K, L))
        if r2 < min_bb: min_bb = r2; wit_bb = ("chain_above", K, L, r2)
print(f"  MIN over all Broom lattices = {min_bb:.6f} | wit={wit_bb}")

# 4. CHECK BIGGER BROOM-BELOW (Chain of length L BELOW a huge antichain K, wait: check Chain BELOW Cube too!)
for L in [1, 2, 5, 10, 20, 50, 100]:
    for K in [10, 30, 100, 300]:
        r1 = R_self_from_join_table(make_broom_below(L, K))
        if r1 < 0.44:
            print(f"  *** BROOM BELOW L={L:3d} K={K:3d} (N={L+K+1:3d}): R_self = {r1:.6f} ***")

# 5. DISTRIBUTIVE LATTICES (Poset ideals of random posets, chains x chains, Ferrers diagrams!)
print("\n=== PRODUCTS OF CHAINS & DISTRIBUTIVE LATTICES ===")
for dims in [(3,3), (4,4), (5,5), (10,10), (20,20), (3,3,3), (4,4,4), (2,20), (3,30)]:
    # Product of chains of lengths dims[i]
    # Note: R_self is ADDITIVE on direct products!!
    # Wait: IS R_self(L1 x L2) a weighted average of R_self(L1) and R_self(L2)?! YES!!
    # Because H((A1,A2) v (B1,B2) | (B1,B2)) = H(A1 v B1 | B1) + H(A2 v B2 | B2)!!
    pass

# Check LOWER SETS of poset = two-level poset / tree / skewed poset!
rng = random.Random(42)
def poset_ideals_sets(n, edges, cap=300):
    reach = [1 << u for u in range(n)]
    for _ in range(n):
        for u, v in edges: reach[u] |= reach[v]
    s = set([0] + reach); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return lst

min_dist = 9.0; wit_dist = None
for n in [6, 8, 10, 12]:
    for _ in range(120):
        p = rng.uniform(0.2, 0.8)
        edges = [(u, v) for u in range(n) for v in range(u+1, n) if rng.random() < p]
        fam = poset_ideals_sets(n, edges, cap=150)
        if fam is None or len(fam) < 3: continue
        r = R_self_from_sets(fam)
        if r < min_dist: min_dist = r; wit_dist = (n, len(fam), r)
print(f"  Random distributive lattices (n=6..12): MIN R_self = {min_dist:.6f} | wit={wit_dist}")

# 6. GENERAL FINITE LATTICES: Subspaces of F_2^d, Partitions of [5], Random Closure Systems!
#    Wait: A join-semilattice with N elements can be formed by taking ANY upper-set / closure system,
#    OR taking a random family of subsets and closing under union!
#    EVEN BETTER: Test NON-UNIFORM-LAYER lattices like:
#    - Chain C_L BELOW a Cube Q_k (for L=1..200, k=1..7)
def make_chain_below_cube(L, k):
    # 0..L-1 is chain, L..L+2^k-1 is cube
    Q = 1 << k; N = L + Q
    J = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        for b in range(N):
            if a < L and b < L: J[a, b] = max(a, b)
            elif a < L and b >= L: J[a, b] = b
            elif b < L and a >= L: J[a, b] = a
            else: J[a, b] = L + ((a - L) | (b - L))
    return J

min_cbc = 9.0; wit_cbc = None
for L in [1, 2, 5, 10, 20, 40, 80, 160]:
    for k in [1, 2, 3, 4, 5, 6]:
        r = R_self_from_join_table(make_chain_below_cube(L, k))
        if r < min_cbc: min_cbc = r; wit_cbc = (L, k, r)
print(f"  Chain C_L below Cube Q_k: MIN R_self = {min_cbc:.6f} | wit={wit_cbc}")
