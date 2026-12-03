import math, random, numpy as np

def R_self_from_sets_fast(elems):
    # elems: list of Python ints (bitmasks)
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

def poset_ideals_from_adj(n, adj, cap=1024):
    reach = [1 << u for u in range(n)]
    for u in range(n - 1, -1, -1):
        for v in range(u + 1, n):
            if adj[u][v]: reach[u] |= reach[v]
    return close_uc([0] + reach, cap=cap)

print("=== 1. FREE DISTRIBUTIVE LATTICES FD(k) (IDEALS OF BOOLEAN CUBE B_k) ===")
for k in [1, 2, 3, 4]:
    # Poset = Boolean cube {0,1}^k of size n = 2^k, u < v iff u subset v
    n = 1 << k
    adj = [[1 if (u != v and (u & v) == u) else 0 for v in range(n)] for u in range(n)]
    fam = poset_ideals_from_adj(n, adj, cap=500)
    print(f"  FD({k}) (|L|={len(fam):3d}): R_self = {R_self_from_sets_fast(fam):.6f}")

print("\n=== 2. IDEALS OF FENCES (ZIG-ZAG POSETS), STARS, BIPARTITE POSETS K_{a,b} ===")
# Fence of length n: 0 < 1 > 2 < 3 > 4 ...
for n in [4, 6, 8, 10, 12]:
    adj = [[0]*n for _ in range(n)]
    for i in range(0, n - 1, 2):
        adj[i][i+1] = 1
        if i + 2 < n: adj[i+2][i+1] = 1 # Wait: need topological order!
    # Reindex: evens 0..e-1 at bottom, odds e..n-1 at top!
    ev = list(range(0, n, 2)); od = list(range(1, n, 2))
    idx_map = {v: i for i, v in enumerate(ev + od)}
    adj = [[0]*n for _ in range(n)]
    for i in range(0, n - 1, 2):
        adj[idx_map[i]][idx_map[i+1]] = 1
        if i + 2 < n: adj[idx_map[i+2]][idx_map[i+1]] = 1
    fam = poset_ideals_from_adj(n, adj, cap=500)
    if fam:
        print(f"  Fence n={n:2d} (|L|={len(fam):3d}): R_self = {R_self_from_sets_fast(fam):.6f}")

# Complete bipartite posets K_{a, b} (a bottom elements < b top elements!)
# Wait: ideals of K_{a, b} = (all subsets of bottom a) U (full bottom a + any subset of top b)!
# i.e. 2^a + 2^b - 1 elements!!
print("\n=== 3. IDEALS OF K_{a, b} (GLUING TWO CUBES: {0,1}^a x 0^b  U  1^a x {0,1}^b) ===")
for a in [1, 2, 3, 4, 5, 6, 8]:
    for b in [1, 2, 3, 4, 5, 6, 8]:
        if (1 << a) + (1 << b) > 600: continue
        fam = [x for x in range(1 << a)] + [((1 << a) - 1) | (y << a) for y in range(1, 1 << b)]
        r = R_self_from_sets_fast(fam)
        if r < 0.45:
            print(f"  K_{{{a},{b}}} (|L|={len(fam):3d}): R_self = {r:.6f}")

# WAIT A SECOND!! CHECK K_{a, b} FOR LARGE a, b (EXACT ANALYTIC FORMULA, NO ENUMERATION!)
# In K_{a, b}: L = ({0,1}^a x 0^b) U (1^a x {0,1}^b), size N = 2^a + 2^b - 1!
# Wait: THAT'S JUST A 2-LEVEL STACK OF CUBES Q_a < Q_b (with 1 overlap)!
# WHAT ABOUT A *TRIPLE* OR *EXPONENTIAL* CHAIN OF POSETS:
#   Wait: What about the IDEALS OF A *ROOTED TREE* (root at TOP vs root at BOTTOM)?!
print("\n=== 4. IDEALS OF ROOTED TREES (BOTH ORIENTATIONS!) ===")
# Orientation A: root at BOTTOM (ideals = subtrees containing root? Wait: upper sets of bottom-rooted tree = lower sets of top-rooted tree!)
# Orientation B: root at TOP (upsets = upward-closed subtrees containing root!)
for branch in [2, 3, 4]:
    for h in [2, 3]:
        n = sum(branch**k for k in range(h + 1))
        if n > 20: continue
        # Top-down order: 0 is root (top!), children are branch*i + 1..branch*i+branch
        # So in topological order (bottom to top), reverse indices!
        # Orientation 1: children < parent (upset of u includes path to root -> root is in every nonempty upset!)
        adj1 = [[0]*n for _ in range(n)]
        for i in range(1, n):
            p = (i - 1) // branch
            # child i < parent p; reverse numbering so u < v implies idx(u) < idx(v): idx(x) = n-1-x
            adj1[n-1-i][n-1-p] = 1
        fam1 = poset_ideals_from_adj(n, adj1, cap=600)
        # Orientation 2: parent < children (upset of root = whole tree; upset of leaf = {leaf})
        adj2 = [[0]*n for _ in range(n)]
        for i in range(1, n):
            p = (i - 1) // branch
            adj2[p][i] = 1
        fam2 = poset_ideals_from_adj(n, adj2, cap=600)
        s1 = f"{R_self_from_sets_fast(fam1):.6f} (|L|={len(fam1)})" if fam1 else ">600"
        s2 = f"{R_self_from_sets_fast(fam2):.6f} (|L|={len(fam2)})" if fam2 else ">600"
        print(f"  Tree b={branch}, h={h} (n={n:2d}): child<parent: {s1} | parent<child: {s2}")

# 5. INSPECT THE EXACT 0.433171 DISTRIBUTIVE LATTICE AND RUN HEAVY SA TO FIND THE TRUE FLOOR!
print("\n=== 5. HEAVY SA ON DISTRIBUTIVE LATTICES (INSPECTING THE TRUE MINIMIZER!) ===")
rng = random.Random(2026)
best = 9.0; best_adj = None; best_fam = None; best_n = 0
for n in [10, 14, 18, 22]:
    for r in range(15):
        # Start from a near-chain poset (high edge prob!) since chains & skewed posets were lowest!
        p = rng.uniform(0.45, 0.92)
        adj = [[1 if (j > i and rng.random() < p) else 0 for j in range(n)] for i in range(n)]
        fam = poset_ideals_from_adj(n, adj, cap=300)
        if fam is None or len(fam) < 4: continue
        cur = R_self_from_sets_fast(fam)
        if cur < best: best = cur; best_adj = [row[:] for row in adj]; best_fam = fam; best_n = n
        for s in range(250):
            T = 0.01 * (0.01 ** (s / 250))
            u = rng.randint(0, n - 2); v = rng.randint(u + 1, n - 1)
            adj[u][v] ^= 1
            nfam = poset_ideals_from_adj(n, adj, cap=300)
            if nfam is None or len(nfam) < 4:
                adj[u][v] ^= 1; continue
            nv = R_self_from_sets_fast(nfam)
            if nv < best: best = nv; best_adj = [row[:] for row in adj]; best_fam = nfam; best_n = n
            if nv < cur or rng.random() < math.exp((cur - nv) / max(T, 1e-9)):
                fam = nfam; cur = nv
            else:
                adj[u][v] ^= 1
    print(f"  Up to n={n:2d}: MIN R_self = {best:.6f} (n={best_n}, |L|={len(best_fam)})")

# Print anatomy of the minimizer!
print(f"\n  BEST MINIMIZER ANATOMY: n={best_n}, |L|={len(best_fam)}, R_self={best:.6f}")
N = len(best_fam)
ps = sorted([sum(1 for e in best_fam if (e >> b) & 1) / N for b in range(best_n)], reverse=True)
print(f"  Sorted bit marginals p = {[round(x, 4) for x in ps]}")
# Distribution of Hamming weights in best_fam
ws = {}
for e in best_fam:
    w = e.bit_count(); ws[w] = ws.get(w, 0) + 1
print(f"  Weight profile: {sorted(ws.items())}")
# Check |L_{>=b}| profile!
up_sizes = sorted([sum(1 for a in best_fam if (a & b) == b) for b in best_fam])
print(f"  |L_{{>=b}}| min/med/mean/max = {up_sizes[0]} / {up_sizes[N//2]} / {sum(up_sizes)/N:.2f} / {up_sizes[-1]}")
print(f"  Compare E[log2(N/|L_{{>=b}}|)] / log2(N) = {sum(math.log2(N/u) for u in up_sizes)/(N*math.log2(N)):.6f}")
