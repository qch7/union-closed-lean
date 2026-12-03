import math, random, numpy as np

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def chain_H(elems, order):
    m = 0; prev = 0.0; out = []
    for b in order:
        m |= (1 << b)
        cur = sub_H_fast(elems, m)
        out.append(cur - prev)
        prev = cur
    return out

def pH_order(elems, order):
    N = len(elems)
    if N <= 1: return 1.0
    hs = chain_H(elems, order)
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in order]
    return sum(hs[i] * ps[i] for i in range(len(order))) / math.log2(N)

def pH_dec(elems, n):
    N = len(elems)
    if N <= 1: return 1.0, [], []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    hs = chain_H(elems, order)
    H = math.log2(N)
    return sum(hs[i] * ps[order[i]] for i in range(n)) / H, [ps[b] for b in order], order

def close_uc(gens, cap=4096):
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
# PART 1: STRUCTURED HARD LITERATURE FAMILIES (Graphs, Hypergraphs, Posets,
#         Poonen/Renaud-type, Imbalanced Splits, Large n up to 14!)
# ==============================================================================
print("=== PART 1: LITERATURE & STRUCTURED HARD FAMILIES ===")
rng = random.Random(20261128)
min_struct = 9.0; wit_struct = None

def check_fam(fam, n, label):
    global min_struct, wit_struct
    if fam is None or len(fam) < 2: return
    val, ps, _ = pH_dec(fam, n)
    if val < min_struct:
        min_struct = val; wit_struct = (label, n, len(fam), val, [round(x,4) for x in ps[:7]])

# 1A. Graph edge closures (+ empty): Cycles C_n, Paths P_n, Petersen graph, Random sparse graphs
for n in range(4, 12):
    # Cycle C_n
    edges = [0] + [(1 << i) | (1 << ((i + 1) % n)) for i in range(n)]
    check_fam(close_uc(edges, cap=4096), n, f"C_{n}")
    # Path P_n
    edges = [0] + [(1 << i) | (1 << (i + 1)) for i in range(n - 1)]
    check_fam(close_uc(edges, cap=4096), n, f"P_{n}")

# Petersen graph (10 vertices, 15 edges)
pet_edges = [(0,1),(1,2),(2,3),(3,4),(4,0),(5,7),(7,9),(9,6),(6,8),(8,5),(0,5),(1,6),(2,7),(3,8),(4,9)]
pet_gens = [0] + [(1 << u) | (1 << v) for u, v in pet_edges]
fam_pet = close_uc(pet_gens, cap=4096)
val_pet, ps_pet, _ = pH_dec(fam_pet, 10)
print(f"  Petersen graph closure: |F|={len(fam_pet)}, pH_dec={val_pet:.6f}, p_top3={[round(x,4) for x in ps_pet[:3]]}")
check_fam(fam_pet, 10, "Petersen")

# 1B. Random 3-uniform & 4-uniform hypergraphs + empty on n=6..12
for n in [6, 7, 8, 9, 10, 12]:
    for t in range(150):
        k_size = rng.choice([2, 3, 4])
        m_edges = rng.randint(3, min(10, n + 2))
        gens = [0]
        for _ in range(m_edges):
            bits = rng.sample(range(n), k_size)
            gens.append(sum(1 << b for b in bits))
        check_fam(close_uc(gens, cap=2048), n, f"rand_{k_size}unif_n{n}")

# 1C. Poset ideals / filters (distributive lattices — EVERY distributive lattice is UC!)
#     Wait: Birkhoff's theorem: lower sets of a poset form a UC (and IC) family!
#     Check random posets on n=5..12 (including skewed posets: chains + antichains, trees, bipartite posets!)
def poset_uppersets(n, edges, cap=4096):
    # edges: list of (u, v) meaning u < v; upset contains v whenever it contains u
    # Compute reachability mask for each u
    reach = [1 << u for u in range(n)]
    for _ in range(n):
        for u, v in edges:
            reach[u] |= reach[v]
    gens = [0] + reach
    return close_uc(gens, cap=cap)

min_poset = 9.0; wit_poset = None
for n in [6, 8, 10, 12]:
    for t in range(200):
        p_edge = rng.uniform(0.15, 0.7)
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p_edge]
        fam = poset_uppersets(n, edges, cap=2048)
        if fam is None or len(fam) < 2: continue
        val, ps, _ = pH_dec(fam, n)
        if val < min_poset:
            min_poset = val; wit_poset = (n, len(fam), val, [round(x,4) for x in ps[:6]])
        check_fam(fam, n, f"poset_n{n}")
print(f"  Poset upsets (distributive lattices, n=6..12): MIN pH_dec = {min_poset:.6f} | wit={wit_poset}")

# 1D. POONEN / RENAUD / FRANKL "ALMOST 1/2" CONSTRUCTIONS:
#     Take F = (0 x F0) U (1 x F1) where F0 has HIGH entropy on A, F1 has HIGH entropy on B,
#     plus small glue! Also test NON-EMPTY-SET families (without 0)!
min_no0 = 9.0; wit_no0 = None
for n in [5, 6, 7, 8, 9]:
    for t in range(300):
        k = rng.randint(3, 8)
        gens = rng.sample(range(1, 1 << n), k)
        fam = close_uc(gens, cap=1024)
        if fam is None or len(fam) < 3: continue
        val, ps, _ = pH_dec(fam, n)
        if val < min_no0:
            min_no0 = val; wit_no0 = (n, len(fam), val, [round(x,4) for x in ps[:6]])
        check_fam(fam, n, f"no0_n{n}")
print(f"  Random UC WITHOUT empty set (n=5..9): MIN pH_dec = {min_no0:.6f} | wit={wit_no0}")

# 1E. EXPLICIT HUNT FOR FAMILIES WITH max_p VERY CLOSE TO 0.5 AND LOW p_2, p_3, ...
#     Use SA minimizing:
#       obj = pH_dec(F)  starting from NEAR-CUBE families (e.g. cube minus elements, or 2 cubes glued!)
min_sa_large = 9.0; wit_sa_large = None
for n in [6, 7, 8, 10]:
    for r in range(12):
        # Seed from diverse families: random generators, or skewed upset + random low sets
        if r % 2 == 0:
            gens = [0] + rng.sample(range(1, 1 << n), rng.randint(4, min(12, n + 4)))
        else:
            # Start from generators with heavy bit 0 and skewed other bits
            gens = [0, 1] + [rng.randint(2, (1 << n) - 1) for _ in range(rng.randint(3, 8))]
        fam = close_uc(gens, cap=2048)
        if fam is None or len(fam) < 4: continue
        cur, cur_ps, _ = pH_dec(fam, n)
        if cur < min_sa_large:
            min_sa_large = cur; wit_sa_large = (n, len(fam), cur, [round(x,4) for x in cur_ps[:7]])
        for s in range(350):
            T = 0.015 * (0.01 ** (s / 350))
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 18:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                ng.pop(rng.randint(1, len(ng) - 1))
            else:
                idx = rng.randint(1, len(ng) - 1)
                nx = ng[idx] ^ (1 << rng.randint(0, n - 1))
                if nx > 0 and nx not in ng: ng[idx] = nx
            nfam = close_uc(ng, cap=2048)
            if nfam is None or len(nfam) < 4: continue
            nv, nps, _ = pH_dec(nfam, n)
            # Slightly penalize trivial cubes (all p = 0.5) to force SA into non-trivial territory!
            # Actually track true nv!
            is_trivial = all(abs(x - 0.5) < 1e-9 or x < 1e-9 or x > 1-1e-9 for x in nps)
            score_cur = cur + (0.02 if all(abs(x - 0.5) < 1e-9 or x < 1e-9 or x > 1-1e-9 for x in cur_ps) else 0.0)
            score_new = nv + (0.02 if is_trivial else 0.0)
            if not is_trivial and nv < min_sa_large:
                min_sa_large = nv; wit_sa_large = (n, len(nfam), nv, [round(x,4) for x in nps[:7]])
            if score_new < score_cur or rng.random() < math.exp((score_cur - score_new) / max(T, 1e-9)):
                gens = ng; fam = nfam; cur = nv; cur_ps = nps

print(f"  Non-trivial SA hunt (n=6..10): MIN pH_dec = {min_sa_large:.6f} | wit={wit_sa_large}")
print(f"  Overall structured MIN pH_dec = {min_struct:.6f} | wit={wit_struct}")

# ==============================================================================
# PART 2: CROSS-REIMER CR(F0, F1) / H(F0) FOR ALL SPLITS (BOTH p_1 >= 1/2 AND p_1 < 1/2!)
#         AND IN ALL ORDERS (dec-p, inc-p, RANDOM order, WORST order!)
# ==============================================================================
print("\n=== PART 2: CROSS-REIMER CR(F0, F1) / H(F0) ACROSS ALL SPLITS & ORDERS ===")
min_cr_ge_dec = 9.0; wit_ge_dec = None
min_cr_lt_dec = 9.0; wit_lt_dec = None # p_b < 1/2 (|F0| > |F1|)!!
min_cr_ge_any = 9.0; wit_ge_any = None
min_cr_lt_any = 9.0; wit_lt_any = None
# Also check CR(F0, F1) / H(F1) when p_b < 1/2!
min_cr_lt_overH1 = 9.0
# Also check: what is MIN of (Excess(F) - alpha^2 Ex0 - (1-alpha)^2 Ex1) / ...
cnt_ge = 0; cnt_lt = 0

for n in [4, 5, 6, 7]:
    for _ in range(800):
        gens = [0] + rng.sample(range(1, 1 << n), rng.choice([3, 4, 5, 6]))
        f = close_uc(gens, cap=400)
        if f is None or len(f) < 4: continue
        N = len(f)
        ps = [sum(1 for e in f if (e >> b) & 1) / N for b in range(n)]
        # Split on EVERY non-constant bit b (both p_b >= 0.5 AND p_b < 0.5!)
        for b0 in range(n):
            if ps[b0] <= 0.0 or ps[b0] >= 1.0: continue
            F0 = [e for e in f if not ((e >> b0) & 1)]
            F1 = [e for e in f if ((e >> b0) & 1)]
            if len(F0) < 2 or len(F1) < 2: continue
            H0 = math.log2(len(F0)); H1 = math.log2(len(F1))
            rest = [b for b in range(n) if b != b0]
            rest_dec = sorted(rest, key=lambda b: -ps[b])
            rest_inc = list(reversed(rest_dec))
            for o_idx, ord_r in enumerate([rest_dec, rest_inc]):
                p0 = [sum(1 for e in F0 if (e >> b) & 1) / len(F0) for b in ord_r]
                p1 = [sum(1 for e in F1 if (e >> b) & 1) / len(F1) for b in ord_r]
                h0 = chain_H(F0, ord_r); h1 = chain_H(F1, ord_r)
                cr = sum(h0[i]*p1[i] + h1[i]*p0[i] for i in range(n - 1))
                ratio0 = cr / H0
                if ps[b0] >= 0.5:
                    if o_idx == 0:
                        cnt_ge += 1
                        if ratio0 < min_cr_ge_dec:
                            min_cr_ge_dec = ratio0; wit_ge_dec = (n, len(F0), len(F1), round(ps[b0],3), round(ratio0,6))
                    if ratio0 < min_cr_ge_any:
                        min_cr_ge_any = ratio0; wit_ge_any = (n, len(F0), len(F1), round(ps[b0],3), round(ratio0,6), o_idx)
                else:
                    if o_idx == 0:
                        cnt_lt += 1
                        if ratio0 < min_cr_lt_dec:
                            min_cr_lt_dec = ratio0; wit_lt_dec = (n, len(F0), len(F1), round(ps[b0],3), round(ratio0,6))
                        if cr / H1 < min_cr_lt_overH1:
                            min_cr_lt_overH1 = cr / H1
                    if ratio0 < min_cr_lt_any:
                        min_cr_lt_any = ratio0; wit_lt_any = (n, len(F0), len(F1), round(ps[b0],3), round(ratio0,6), o_idx)

print(f"  Splits checked: p_b>=0.5: {cnt_ge}, p_b<0.5: {cnt_lt}")
print(f"  [p_b >= 0.5] MIN CR/H0 (dec-p) = {min_cr_ge_dec:.6f} | wit={wit_ge_dec}")
print(f"  [p_b >= 0.5] MIN CR/H0 (any)   = {min_cr_ge_any:.6f} | wit={wit_ge_any}")
print(f"  [p_b <  0.5] MIN CR/H0 (dec-p) = {min_cr_lt_dec:.6f} | wit={wit_lt_dec}")
print(f"  [p_b <  0.5] MIN CR/H0 (any)   = {min_cr_lt_any:.6f} | wit={wit_lt_any}")
print(f"  [p_b <  0.5] MIN CR/H1 (dec-p) = {min_cr_lt_overH1:.6f}")
