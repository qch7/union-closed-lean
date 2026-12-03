import math, random, numpy as np
from itertools import combinations

def R_self_from_sets_fast(elems):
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

def R_self_mc_from_sets(elems, samples_b=200, seed=42):
    # Exact H(A | B=b) for a random sample of b's! (Unbiased estimator of 1 - H(AUB|B)/H(A)!)
    rng = random.Random(seed)
    N = len(elems)
    H = math.log2(N)
    bs = rng.sample(elems, min(samples_b, N))
    tot = 0.0
    for b in bs:
        counts = {}
        for a in elems:
            u = a | b
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    return 1.0 - (tot / len(bs)) / H

def close_uc(gens, cap=5000):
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

# 1. Young's lattice m x m for m = 2..7!
print("=== 1. YOUNG'S LATTICE m x m (LATTICE PATHS, SIZE C(2m, m)) ===")
for m in [2, 3, 4, 5, 6]:
    # Generate all non-decreasing tuples 0 <= x_1 <= ... <= x_m <= m
    # Represent as bitmask of length m*m? Better: tuple of ints, join = elementwise max!
    paths = []
    def gen(idx, prev, cur):
        if idx == m:
            paths.append(tuple(cur)); return
        for v in range(prev, m + 1):
            cur.append(v); gen(idx + 1, v, cur); cur.pop()
    gen(0, 0, [])
    N = len(paths); H = math.log2(N)
    rng = random.Random(100 + m)
    bs = paths if N <= 300 else rng.sample(paths, 150)
    tot = 0.0
    for b in bs:
        counts = {}
        for a in paths:
            u = tuple(ai if ai >= bi else bi for ai, bi in zip(a, b))
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    r = 1.0 - (tot / len(bs)) / H
    print(f"  Grid {m}x{m} (N={N:4d}, H={H:.3f}): R_self = {r:.6f} ({'exact' if N<=300 else 'MC-150'})")

# 2. 3D Plane partitions (ideals of a x b x c box!)
print("\n=== 2. 3D PLANE PARTITIONS (IDEALS OF a x b x c BOX) ===")
def ideals_3d(a, b, c, cap=2000):
    n = a * b * c
    reach = [0] * n
    def idx(i, j, k): return (i*b + j)*c + k
    for i in range(a-1, -1, -1):
        for j in range(b-1, -1, -1):
            for k in range(c-1, -1, -1):
                u = idx(i, j, k)
                m = 1 << u
                if i+1 < a: m |= reach[idx(i+1, j, k)]
                if j+1 < b: m |= reach[idx(i, j+1, k)]
                if k+1 < c: m |= reach[idx(i, j, k+1)]
                reach[u] = m
    return close_uc([0] + reach, cap=cap)

for dims in [(2,2,2), (2,2,3), (2,3,3), (2,2,4), (3,3,3)]:
    fam = ideals_3d(*dims, cap=2000)
    if fam:
        r = R_self_from_sets_fast(fam) if len(fam) <= 300 else R_self_mc_from_sets(fam, 150)
        print(f"  Box {dims} (N={len(fam):4d}): R_self = {r:.6f}")

# 3. Subspace lattice of F_2^d (d=2, 3, 4) — NON-DISTRIBUTIVE MODULAR LATTICE!
print("\n=== 3. SUBSPACE LATTICE OF F_2^d (MODULAR, NON-DISTRIBUTIVE) ===")
for d in [2, 3, 4]:
    # Generate all linear subspaces of F_2^d represented as bitmask of nonzero vectors (2^d - 1 bits)!
    # Wait: join of subspaces U, V is span(U U V), NOT set union!
    # So build join table directly!
    vecs = list(range(1, 1 << d))
    subspaces = {frozenset([0])}
    # BFS adding vectors
    lst = [frozenset([0])]; idx = 0
    while idx < len(lst):
        S = lst[idx]
        for v in vecs:
            if v not in S:
                ns = frozenset(S | {x ^ v for x in S})
                if ns not in subspaces:
                    subspaces.add(ns); lst.append(ns)
        idx += 1
    N = len(lst)
    sub_to_id = {s: i for i, s in enumerate(lst)}
    H = math.log2(N)
    tot = 0.0
    for b in lst:
        counts = {}
        for a in lst:
            # span(a U b) = {x ^ y : x in a, y in b}
            sp = frozenset(x ^ y for x in a for y in b)
            u = sub_to_id[sp]
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    print(f"  Subspaces(F_2^{d}) (N={N:3d}): R_self = {1.0 - (tot/N)/H:.6f}")

# 4. Partition lattice Pi_n (n=3, 4, 5) — GEOMETRIC, NON-MODULAR LATTICE!
print("\n=== 4. PARTITION LATTICE Pi_n (GEOMETRIC, NON-MODULAR) ===")
def all_partitions(n):
    if n == 0: return [()]
    res = []
    for p in all_partitions(n - 1):
        for i in range(len(p)):
            np_ = list(p); np_[i] = np_[i] | (1 << (n - 1))
            res.append(tuple(sorted(np_)))
        res.append(tuple(sorted(list(p) + [1 << (n - 1)])))
    return res

def join_parts(p1, p2):
    # Connected components of blocks!
    blocks = list(p1) + list(p2)
    merged = []
    while blocks:
        cur = blocks.pop()
        changed = True
        while changed:
            changed = False
            rest = []
            for b in blocks:
                if cur & b: cur |= b; changed = True
                else: rest.append(b)
            blocks = rest
        merged.append(cur)
    return tuple(sorted(merged))

for n in [3, 4, 5]:
    parts = all_partitions(n)
    N = len(parts); H = math.log2(N)
    tot = 0.0
    for b in parts:
        counts = {}
        for a in parts:
            u = join_parts(a, b)
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    print(f"  Partition lattice Pi_{n} (N={N:3d}): R_self = {1.0 - (tot/N)/H:.6f}")

# 5. UPPER-TRUNCATED HYPERCUBE: {0} U {S in {0,1}^n : |S| >= k}
print("\n=== 5. {0} U {S : |S| >= k} (SYMMETRIC THRESHOLD UC) ===")
for n in [6, 8, 10]:
    for k in range(1, n):
        fam = [0] + [x for x in range(1 << n) if x.bit_count() >= k]
        if len(fam) > 600: continue
        r = R_self_from_sets_fast(fam) if len(fam) <= 250 else R_self_mc_from_sets(fam, 120)
        if r < 0.45:
            print(f"  Sym n={n} k={k} (N={len(fam)}): R_self = {r:.6f}")

# 6. POSET OF WEIGHTS / TRIANGULAR / EXPONENTIAL CONE IDEALS (trying to beat 0.4314!)
print("\n=== 6. TRIANGULAR / CONE / MULTILAYER POSET IDEALS ===")
# Chain of length L with k parallel elements at top, or poset of a staircase!
# Try: n elements, layer sizes [1, 1, ..., 1, 2, 2, 3, 3, ...] where each layer < next layer!
def layered_poset_ideals(layers, cap=1500):
    n = sum(layers)
    adj = [[0]*n for _ in range(n)]
    off = 0
    for i in range(len(layers) - 1):
        for u in range(off, off + layers[i]):
            for v in range(off + layers[i], off + layers[i] + layers[i+1]):
                adj[u][v] = 1
        off += layers[i]
    reach = [1 << u for u in range(n)]
    for u in range(n - 1, -1, -1):
        for v in range(u + 1, n):
            if adj[u][v]: reach[u] |= reach[v]
    return close_uc([0] + reach, cap=cap)

for layers in [
    [1, 2, 3, 4],
    [1, 1, 2, 2, 3, 3],
    [1, 1, 1, 2, 2, 3, 4],
    [4, 3, 2, 1],
    [3, 3, 2, 2, 1, 1],
    [1, 2, 3, 4, 5],
    [2, 2, 2, 2, 2],
    [1, 1, 2, 3, 4, 5],
]:
    fam = layered_poset_ideals(layers, cap=1500)
    if fam:
        r = R_self_from_sets_fast(fam) if len(fam) <= 300 else R_self_mc_from_sets(fam, 150)
        print(f"  Layers {layers} (N={len(fam):4d}): R_self = {r:.6f}")

# 7. WHAT ABOUT THE *EXACT* OPPOSITE OF A STACK OF CUBES:
#    A *LOWER* TRUNCATION OF A POSET? No, lower sets aren't join-closed!
#    WHAT ABOUT AN *UPPER* SUBSET OF A CHAIN OF CUBES / YOUNG LATTICE (e.g. ALL PARTITIONS OF SIZE >= K IN m x m)?!
print("\n=== 7. UPPER TRUNCATIONS OF YOUNG LATTICE 5x5 ({x : sum(x) >= K}) ===")
m = 5
paths = []
def gen5(idx, prev, cur):
    if idx == m: paths.append(tuple(cur)); return
    for v in range(prev, m + 1):
        cur.append(v); gen5(idx + 1, v, cur); cur.pop()
gen5(0, 0, [])
for K in [0, 3, 6, 9, 12, 15, 18]:
    sub = [p for p in paths if sum(p) >= K]
    N = len(sub); H = math.log2(N)
    tot = 0.0
    for b in sub:
        counts = {}
        for a in sub:
            u = tuple(ai if ai >= bi else bi for ai, bi in zip(a, b))
            counts[u] = counts.get(u, 0) + 1
        tot += -sum((c / N) * math.log2(c / N) for c in counts.values())
    print(f"  5x5 with sum >= {K:2d} (N={N:3d}): R_self = {1.0 - (tot/N)/H:.6f}")
