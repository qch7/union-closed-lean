import math, random
import numpy as np

def D(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def exact_avg_D(F, n):
    """Exact E_{pi ~ S_n}[D_pi(F)] / H(F) via subset DP over revealed bit masks.
    Only for n <= 16.
    """
    m = len(F)
    H = math.log2(m)
    # Wait: even better! Use exact recursion over subfamilies (memoized by frozenset of elements!)
    # For small |F| or structured families, memoizing by tuple(F) is super fast even for large n!
    memo = {}
    def rec(sub, active_bits):
        k = len(sub)
        if k <= 1:
            return 0.0
        # Filter to bits that actually vary on sub? Wait: non-varying bits contribute 0
        # AND wait: in uniform random perm of ALL n bits, non-varying bits just get skipped
        # without changing the relative uniform order of the varying bits!
        # PROVE THAT: If a bit is constant on `sub`, picking it produces D(0)=0 or D(1)=0 and leaves `sub` unchanged!
        # So restricting to varying bits gives the EXACT same E_{pi}[D_pi(sub)]!!
        var_bits = []
        or_mask = 0
        and_mask = (1 << n) - 1
        for x in sub:
            or_mask |= x
            and_mask &= x
        diff = or_mask ^ and_mask
        if diff == 0:
            return 0.0
        key = sub
        if key in memo:
            return memo[key]
        # Extract varying bits
        v = diff
        tot = 0.0
        cnt = 0
        while v:
            lsb = v & -v
            v ^= lsb
            cnt += 1
            s0 = tuple(x for x in sub if not (x & lsb))
            s1 = tuple(x for x in sub if (x & lsb))
            p = len(s1) / k
            tot += D(p) + (1.0 - p) * rec(s0, None) + p * rec(s1, None)
        res = tot / cnt
        memo[key] = res
        return res
    return rec(tuple(sorted(F)), None) / H

def mc_avg_D(F, n, trials=2000, seed=42):
    rng = random.Random(seed)
    m = len(F)
    H = math.log2(m)
    bits = list(range(n))
    tot_all = 0.0
    for _ in range(trials):
        rng.shuffle(bits)
        buckets = [F]
        tot = 0.0
        for b in bits:
            mask = 1 << b
            nb_list = []
            for B in buckets:
                nb = len(B)
                if nb <= 1: continue
                b1 = [x for x in B if x & mask]
                n1 = len(b1)
                if 0 < n1 < nb:
                    tot += (nb / m) * D(n1 / nb)
                    b0 = [x for x in B if not (x & mask)]
                    if len(b0) > 1: nb_list.append(b0)
                    if n1 > 1: nb_list.append(b1)
                else:
                    nb_list.append(B)
            buckets = nb_list
            if not buckets: break
        tot_all += tot
    return (tot_all / trials) / H

def is_separating(F, n):
    # Two coordinates i, j are duplicates if x_i == x_j for all x in F
    cols = set()
    for i in range(n):
        col = tuple((x >> i) & 1 for x in F)
        if col in cols:
            return False
        cols.add(col)
    return True

def is_uc(F):
    S = set(F)
    for x in F:
        for y in F:
            if (x | y) not in S:
                return False
    return True

# ======================================================================
# 1. Exact DP for Cube(a) < Chain(M) — NO enumeration needed, just O(M^2) or closed recursion!
# Wait: on Cube(a) < Chain(M), let's test BOTH small exact and large M!
# Wait: a state in Cube(a) < Chain(M) during random revelation of varying bits is:
#   - either a pure Chain of length r (has E[D] = 0!)
#   - or a pure Cube of dim a' (has E[D] = 0!)
#   - or (a' remaining Cube bits, R remaining Chain bits) where:
#       size = 2^{a'} + R  (representing Cube(a') at k=0 plus R chain elements 1..R!)
#     WAIT A SECOND!! IS THAT TRUE?!
#     Check! If we reveal a Cube bit and it's 0 -> all R chain bits become 0 -> pure Cube(a'-1) -> E[D]=0!
#     If we reveal a Cube bit and it's 1 -> we get Cube(a'-1) + R chain elements -> state (a'-1, R)!
#     If we reveal the j-th chain bit (j in 1..R):
#       - if 1 (prob (R-j+1)/(2^{a'}+R)): pure Chain of length (R-j+1) -> E[D]=0!
#       - if 0 (prob (2^{a'}+j-1)/(2^{a'}+R)): state (a', j-1)!
#     OMG!! THAT'S AN **EXACT** 2-LINE O(a * M) DP FOR ARBITRARILY LARGE (a, M)!!
# ======================================================================
def exact_cube_below_chain(a_max, M_max):
    # dp[a][R] = E[D] for state (a, R) (NOT divided by H)
    # Use prefix sums to compute in O(a_max * M_max)!
    # Wait: for state (a, R):
    #   tot = a * [ D((2^{a-1}+R)/(2^a+R)) + ((2^{a-1}+R)/(2^a+R)) * dp[a-1][R] ]
    #       + sum_{j=1}^R [ D((R-j+1)/(2^a+R)) + ((2^a+j-1)/(2^a+R)) * dp[a][j-1] ]
    #   dp[a][R] = tot / (a + R)
    # Wait: verify this exact DP against brute-force `exact_avg_D` on small (a, M)!
    dp = [[0.0] * (M_max + 1) for _ in range(a_max + 1)]
    for a in range(0, a_max + 1):
        pow_a = 1 << a
        pref_w_dp = 0.0 # sum_{j=1}^R (pow_a + j - 1) * dp[a][j-1]
        for R in range(1, M_max + 1):
            N = pow_a + R
            tot = 0.0
            if a > 0:
                p_a = ((pow_a >> 1) + R) / N
                tot += a * (D(p_a) + p_a * dp[a - 1][R])
            # Chain bits j=1..R: D((R-j+1)/N) = D(t/N) for t=1..R
            # Wait: let's just sum directly for moderate M_max <= 2000
            sum_D_chain = sum(D(t / N) for t in range(1, R + 1))
            pref_w_dp += (pow_a + R - 1) * dp[a][R - 1]
            tot += sum_D_chain + pref_w_dp / N
            dp[a][R] = tot / (a + R)
    return dp

# Verify against brute-force on (a=3, M=5)!
def build_cube_below_chain(a, M):
    F = []
    for x in range(1 << a):
        F.append(x)
    full_a = (1 << a) - 1
    for k in range(1, M + 1):
        c_mask = ((1 << k) - 1) << a
        F.append(full_a | c_mask)
    return F

F_test = build_cube_below_chain(3, 5)
assert is_uc(F_test) and is_separating(F_test, 8)
bf_val = exact_avg_D(F_test, 8)
dp_tbl = exact_cube_below_chain(3, 5)
dp_val = dp_tbl[3][5] / math.log2(len(F_test))
print(f"Verify Cube(3)<Chain(5): BF={bf_val:.12f}, DP={dp_val:.12f}, diff={abs(bf_val-dp_val):.2e}")

# Scan Cube(a) < Chain(M) up to a=14, M=2000!
dp_big = exact_cube_below_chain(14, 1500)
best = (-1.0, 0, 0)
for a in range(1, 15):
    for M in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1500]:
        val = dp_big[a][M] / math.log2((1 << a) + M)
        if val > best[0]:
            best = (val, a, M)
print(f"Best Cube(a)<Chain(M) (a<=14, M<=1500): {best[0]:+.6f} at a={best[1]}, M={best[2]}")
for a in [1, 2, 4, 6, 8, 10, 12, 14]:
    row = [(M, dp_big[a][M] / math.log2((1 << a) + M)) for M in [16, 64, 256, 1024, 1500]]
    print(f"  a={a:2d}: " + ", ".join(f"M={M}:{v:+.5f}" for M, v in row))

# ======================================================================
# 2. WAIT A SECOND! What about Cube(a) < (k parallel Chains of length M)?
#    OR an ITERATED TOWER: Cube(a) < Chain(M1) < Chain(M2) ...?
#    Wait: Chain(M1) < Chain(M2) is just Chain(M1+M2)!
#    What about: F = ({0^M} x Cube(a)) U (Chain(M) x {1^a})? That's Cube(a)<Chain(M).
#    What about: MULTIPLE DISJOINT CHAINS attached to Cube(a)?
#      No! If you have two chains C1, C2 both > Cube(a), UC forces C1 x C2!
#    WAIT A SECOND! TEST Cube(a) < (Chain(M1) x Chain(M2) x ... x Chain(Mk))!!
#    Wait: in Cube(a) < Chain(M)^k:
#      Size of top = (M+1)^k - 1 (excluding 0^{kM}), bits of top = k*M!
#      Size of bottom = 2^a, bits = a!
#      Here the top has (M+1)^k elements (EXPONENTIAL in k!) with k*M bits!
# ======================================================================
print("\n=== Test 2: Cube(a) < Chain(M)^k (separating UC!) ===")
def build_cube_below_chain_pow(a, M, k):
    # Bottom: Cube(a) x 0^{kM}
    # Top: {1^a} x (Chain(M)^k \ {0^{kM}})
    F = list(range(1 << a))
    full_a = (1 << a) - 1
    # Build Chain(M)^k recursively
    chains = [0]
    for c in range(k):
        nxt = []
        shift = a + c * M
        for base in chains:
            for r in range(M + 1):
                nxt.append(base | (((1 << r) - 1) << shift))
        chains = nxt
    for mask in chains:
        if mask != 0:
            F.append(full_a | mask)
    return F, a + k * M

for a, M, k in [(2, 3, 2), (3, 3, 2), (4, 3, 2), (5, 3, 2), (4, 4, 2), (6, 4, 2), (6, 2, 3), (8, 2, 4), (5, 2, 3), (10, 2, 5)]:
    F, n = build_cube_below_chain_pow(a, M, k)
    if len(F) <= 1500:
        if len(F) <= 80:
            assert is_uc(F) and is_separating(F, n)
        val = mc_avg_D(F, n, trials=800)
        print(f"  Cube({a}) < Chain({M})^{k}: n={n:2d}, |F|={len(F):4d}, avgD/H = {val:+.5f}")

# ======================================================================
# 3. WAIT A SECOND! What about a GENERAL SPARSE SEPARATING UC FAMILY?
#    Take ANY poset P of size n! Its distributive lattice J(P) (order ideals) is UC and separating!
#    Wait: for J(P), the complement of an order ideal is an order filter (dual poset P^op).
#    So J(P) has MAXIMAL avgD/H when P is maximally ASYMMETRIC (e.g., wide at bottom, narrow at top, OR vice versa!).
#    Test POSESTS:
#      - Broom / Comet: Chain(L) below Antichain(W), and Antichain(W) below Chain(L)
#      - Tree posets (complete binary tree of height h, rooted at bottom vs rooted at top!)
#      - Crown / bipartite posets: W_bot elements all < W_top elements!
#      - Wait: what is J(W_bot < W_top)?!
#        An ideal is EITHER any subset of W_bot (Cube(W_bot)) OR all of W_bot plus any subset of W_top (Cube(W_top))!
#        That's Cube(W_bot) < Cube(W_top)!
#      - WHAT ABOUT A ROOTED TREE POSET (every node has d children)?!
#        Let's test rooted trees (root at top vs root at bottom) and multi-layer posets!
# ======================================================================
print("\n=== Test 3: Asymmetric Posets J(P) (Distributive Lattices, 100% Separating UC!) ===")
def order_ideals(n, edges):
    # edges: list of (u, v) meaning u < v (so if v in ideal, u must be in ideal)
    # Wait: in UC convention, closed under OR = order filters OR order ideals (both are closed under union!)
    # Check: union of two order ideals IS an order ideal!
    # Wait: for u < v, if v in I then u in I. So x_v <= x_u (bit u is >= bit v).
    # Build recursively via bitmasks!
    req = [0] * n
    # Transitive closure
    adj = [[False]*n for _ in range(n)]
    for u, v in edges:
        adj[u][v] = True
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if adj[i][k] and adj[k][j]:
                    adj[i][j] = True
    for v in range(n):
        for u in range(n):
            if adj[u][v]:
                req[v] |= (1 << u)
    # Generate all ideals (down-sets) by backtracking
    ideals = []
    def bt(i, mask):
        if i == n:
            ideals.append(mask)
            return
        # Option 0: don't include i
        bt(i + 1, mask)
        # Option 1: include i if all req[i] already included? Wait: order nodes topologically!
    # Better: topological order so req[v] only uses < v
    indeg = [0]*n
    for u in range(n):
        for v in range(n):
            if adj[u][v]: indeg[v] += 1
    order = []
    rem = set(range(n))
    while rem:
        for v in list(rem):
            if all(not adj[u][v] for u in rem):
                order.append(v); rem.remove(v); break
    # Reindex by topological order
    pos = {v: idx for idx, v in enumerate(order)}
    req2 = [0]*n
    for v in range(n):
        for u in range(n):
            if adj[u][v]:
                req2[pos[v]] |= (1 << pos[u])
    def bt2(idx, mask):
        if len(ideals) > 5000: return
        if idx == n:
            ideals.append(mask)
            return
        bt2(idx + 1, mask)
        if (mask & req2[idx]) == req2[idx]:
            bt2(idx + 1, mask | (1 << idx))
    bt2(0, 0)
    return ideals

# Test 3a: Rooted d-ary trees (root at bottom: root < children; and root at top: children < root)
for name, edges, n in [
    ("BinTree(h=3, root<leaf)", [(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)], 7),
    ("BinTree(h=3, leaf<root)", [(1,0),(2,0),(3,1),(4,1),(5,2),(6,2)], 7),
    ("BinTree(h=4, root<leaf)", [(i, 2*i+1) for i in range(7)] + [(i, 2*i+2) for i in range(7)], 15),
    ("BinTree(h=4, leaf<root)", [(2*i+1, i) for i in range(7)] + [(2*i+2, i) for i in range(7)], 15),
    ("3-aryTree(h=3, root<leaf)", [(0,1),(0,2),(0,3),(1,4),(1,5),(1,6),(2,7),(2,8),(2,9),(3,10),(3,11),(3,12)], 13),
    ("3-aryTree(h=3, leaf<root)", [(1,0),(2,0),(3,0),(4,1),(5,1),(6,1),(7,2),(8,2),(9,2),(10,3),(11,3),(12,3)], 13),
    ("Star(1 < 10)", [(0, i) for i in range(1, 11)], 11),
    ("Star(10 < 1)", [(i, 0) for i in range(1, 11)], 11),
    ("Chain(10) < Anti(4)", [(i, i+1) for i in range(9)] + [(9, 10+j) for j in range(4)], 14),
    ("Anti(4) < Chain(10)", [(j, 4) for j in range(4)] + [(4+i, 4+i+1) for i in range(9)], 14),
    ("Bip(3 < 8)", [(i, 3+j) for i in range(3) for j in range(8)], 11),
    ("Bip(8 < 3)", [(i, 8+j) for i in range(8) for j in range(3)], 11),
    ("Fence-asymm: 2<4<8 (tree-like)", [(0,2),(0,3),(1,4),(1,5),(2,6),(2,7),(3,8),(3,9),(4,10),(4,11),(5,12),(5,13)], 14),
    ("Comb: Chain(6) with teeth above", [(i,i+1) for i in range(5)] + [(i, 6+i) for i in range(6)], 12),
    ("Comb: Chain(6) with teeth below", [(i,i+1) for i in range(5)] + [(6+i, i) for i in range(6)], 12),
]:
    F = order_ideals(n, edges)
    if len(F) <= 5000:
        val = exact_avg_D(F, n) if len(F) <= 60 else mc_avg_D(F, n, trials=1000)
        print(f"  {name:34s}: n={n:2d}, |F|={len(F):4d}, avgD/H = {val:+.5f}")
