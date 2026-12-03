import math, numpy as np

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# First: check what happens for general POSETS (filters = distributive lattice = UC & IC!)
# Represent a poset on n elements by upper-triangular reachability matrix R (i < j => R[i,j]=1 means i <= j).
# Filters: S such that i in S and R[i,j]=1 => j in S.
# For n <= 12, we can enumerate all filters fast if |F| <= 2000, and compute E_pi[D_pi] by Monte Carlo (or exact DP for n <= 10)!

def filters_of_poset(n, edges):
    # edges: list of (u, v) meaning u < v (so u in S => v in S)
    # transitive closure
    reach = [1 << i for i in range(n)]
    changed = True
    while changed:
        changed = False
        for u, v in edges:
            if (reach[u] | reach[v]) != reach[u]:
                reach[u] |= reach[v]
                changed = True
    # Check separating: all principal filters reach[u] must be distinct!
    if len(set(reach)) < n:
        return None
    # Enumerate filters by recursion/branching
    res = []
    def dfs(i, cur_mask):
        if i == n:
            res.append(cur_mask)
            return
        # Option 0: don't include i (only valid if i not already forced in cur_mask)
        if not ((cur_mask >> i) & 1):
            dfs(i + 1, cur_mask)
        # Option 1: include i (forces reach[i])
        dfs(i + 1, cur_mask | reach[i])
    dfs(0, 0)
    return res

def mc_avg_D(F, n, trials=400, seed=0):
    rng = np.random.default_rng(seed)
    F_arr = np.array(F, dtype=np.int64)
    N = len(F_arr)
    H = math.log2(N)
    # Actually for one perm, we can compute EXACT D_pi(F, perm) in O(n * |F|) using bucket splitting!
    vals = []
    for _ in range(trials):
        perm = rng.permutation(n)
        groups = [F_arr]
        tot = 0.0
        for b in perm:
            ng = []
            for g in groups:
                m = len(g)
                if m <= 1:
                    ng.append(g); continue
                bits = (g >> int(b)) & 1
                c1 = int(bits.sum())
                if 0 < c1 < m:
                    tot += (m / N) * D_s(c1 / m)
                    ng.append(g[bits == 0])
                    ng.append(g[bits == 1])
                else:
                    ng.append(g)
            groups = ng
        vals.append(tot)
    m = float(np.mean(vals))
    se = float(np.std(vals) / math.sqrt(trials))
    return m, se, H, m / H

# Wait: test structured posets AND SA over posets!
# Structured poset 1: "Generalized Chain-below-Cube":
#   Bottom: poset P_bot of size n_bot; Top: antichain B of size b; ALL of P_bot < ALL of B!
# What if P_bot is NOT a chain, e.g., P_bot = antichain? Wait: if P_bot is antichain of size a, then filters = 2^b + 2^a - 1 (self-dual when a=b!).
# What if P_bot = disjoint union of k chains of length L?
print("=== TEST 1: k DISJOINT CHAINS OF LENGTH L BELOW CUBE(b) ===", flush=True)
for k, L, b in [(1, 8, 3), (2, 4, 4), (2, 8, 6), (3, 3, 5), (3, 4, 6), (4, 2, 6), (5, 2, 7)]:
    # nodes: 0..k*L-1 are chains, k*L..k*L+b-1 are cube B
    n = k * L + b
    edges = []
    for j in range(k):
        for i in range(L - 1):
            edges.append((j * L + i, j * L + i + 1))
        for t in range(b):
            edges.append((j * L + L - 1, k * L + t))
    F = filters_of_poset(n, edges)
    if F and len(F) <= 4000:
        m, se, H, rat = mc_avg_D(F, n, trials=250)
        print(f"  k={k} L={L} b={b} n={n:2d} |F|={len(F):4d} H={H:6.3f} | E[D]={m:+.4f}+/-{se:.4f} | ratio={rat:+.5f}", flush=True)

# Structured poset 2: What if we take a SEPARATING NON-DISTRIBUTIVE UC family?
# E.g. Union-closure of (all singletons of B) + (some sparse low-weight generators)?
# Wait: what about the "Sparse Hypergraph / Antichain" family:
# Take F = {empty} union {all sets of size >= k}? No, that has p > 1/2 (D < 0).
# WAIT A SECOND!! WHAT ABOUT THE **CONVERSE**:
# A union-closed family where almost all sets have SMALL size? Impossible by union closure unless they are in a small union!
# WAIT: What about **F = {S subset [m] : S in F_1} union ...** where we add a **HUGE number of low-frequency bits**?
# Wait: how can you add a bit with TINY frequency p_i << 1/2 to a UC family while staying SEPARATING and UC?!
# Take ANY UC family G on [b] (say 2^{[b]}), and attach L "tail sets" T_1, ..., T_L that are ALL >= [b] (just like Chain(L) below Cube(b)),
# OR take a **tree** of tails, OR take **ALL 2-element subsets of a small set**?
# Let's run Simulated Annealing on BOTH:
#   (A) General posets of n = 10, 12, 14 (maximizing E_pi[D_pi] / H(U))
#   (B) General separating UC families of n = 7, 8, 9 (maximizing E_pi[D_pi] / H(U))!

print("\n=== TEST 2: SA OVER GENERAL SEPARATING POSETS (n=10, 12) ===", flush=True)
rng = np.random.default_rng(123)
for n in [10, 12]:
    # Start from Chain(n-3) below Cube(3)
    best_rat = -99.0
    best_edges = None
    cur_adj = np.zeros((n, n), dtype=int)
    for i in range(n - 4): cur_adj[i, i + 1] = 1
    for j in range(n - 3, n): cur_adj[n - 4, j] = 1
    def eval_adj(adj, trials=80):
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j]]
        F = filters_of_poset(n, edges)
        if F is None or len(F) < 4 or len(F) > 1500: return -99.0, 0
        m, se, H, rat = mc_avg_D(F, n, trials=trials, seed=7)
        return rat, len(F)
    cur_rat, cur_N = eval_adj(cur_adj, trials=80)
    best_rat = cur_rat; best_adj = cur_adj.copy()
    for step in range(400):
        T = 0.02 * (0.99 ** step)
        cand = cur_adj.copy()
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n))
        cand[i, j] ^= 1
        r, N = eval_adj(cand, trials=60)
        if r > cur_rat or (r > -50 and rng.random() < math.exp((r - cur_rat) / max(T, 1e-4))):
            cur_adj = cand; cur_rat = r
            if r > best_rat:
                best_rat = r; best_adj = cand.copy()
    # High-precision re-eval of best
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if best_adj[i, j]]
    F = filters_of_poset(n, edges)
    m, se, H, rat = mc_avg_D(F, n, trials=1000, seed=99)
    print(f"  n={n} |F|={len(F)} H={H:.3f} | BEST ratio = {rat:+.5f} (+/-{se/H:.5f}) | edges={len(edges)}", flush=True)

print("\n=== TEST 3: SA OVER GENERAL (NON-DISTRIBUTIVE) SEPARATING UC FAMILIES (n=7, 8) ===", flush=True)
def closure(gens):
    S = set(gens)
    while True:
        lst = list(S)
        new = set(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

def is_sep(F, n):
    cols = []
    for b in range(n):
        c = tuple((x >> b) & 1 for x in F)
        if all(v == 0 for v in c) or all(v == 1 for v in c): return False
        cols.append(c)
    return len(set(cols)) == n

for n in [7, 8]:
    best_rat = -99.0; best_F = None
    for restart in range(12):
        # random generators
        k = int(rng.integers(3, n + 3))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k)]
        F = closure(gens)
        if not is_sep(F, n) or len(F) < 4: continue
        m, se, H, cur_rat = mc_avg_D(F, n, trials=50, seed=11)
        cur_gens = list(set(gens))
        for step in range(80):
            cand_gens = list(cur_gens)
            if rng.random() < 0.5 and len(cand_gens) > 3:
                cand_gens.pop(int(rng.integers(0, len(cand_gens))))
            else:
                cand_gens.append(int(rng.integers(0, 1 << n)))
            F2 = closure(cand_gens)
            if not is_sep(F2, n) or len(F2) < 4 or len(F2) > 512: continue
            m2, se2, H2, r2 = mc_avg_D(F2, n, trials=50, seed=11)
            if r2 >= cur_rat:
                cur_rat = r2; cur_gens = cand_gens; F = F2
                if r2 > best_rat:
                    best_rat = r2; best_F = F2
    if best_F:
        m, se, H, rat = mc_avg_D(best_F, n, trials=1000, seed=99)
        print(f"  n={n} |F|={len(best_F)} H={H:.3f} | BEST ratio = {rat:+.5f} (+/-{se/H:.5f})", flush=True)
