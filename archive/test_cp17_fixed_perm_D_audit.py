import math
import itertools
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def uc_closure(gens):
    F = set(gens)
    while True:
        new_s = set()
        fl = list(F)
        for a in fl:
            for b in fl:
                u = a | b
                if u not in F:
                    new_s.add(u)
        if not new_s:
            break
        F |= new_s
    return sorted(F)

def eval_D_perm(F, perm):
    # Exact D_pi(F) for fixed permutation perm
    N = len(F)
    groups = [F]
    total_D = 0.0
    for j in perm:
        bit = 1 << j
        ngroups = []
        for g in groups:
            g0 = [s for s in g if not (s & bit)]
            g1 = [s for s in g if (s & bit)]
            x = len(g1) / len(g)
            total_D += (len(g) / N) * D(x)
            if g0: ngroups.append(g0)
            if g1: ngroups.append(g1)
        groups = ngroups
    return total_D

def greedy_D_perm(F, n):
    N = len(F)
    rem = list(range(n))
    groups = [F]
    perm = []
    total_D = 0.0
    while rem:
        best_j = None
        best_d = 1e9
        best_ng = None
        for j in rem:
            bit = 1 << j
            d = 0.0
            ng = []
            for g in groups:
                g0 = [s for s in g if not (s & bit)]
                g1 = [s for s in g if (s & bit)]
                d += (len(g) / N) * D(len(g1) / len(g))
                if g0: ng.append(g0)
                if g1: ng.append(g1)
            if d < best_d:
                best_d = d; best_j = j; best_ng = ng
        perm.append(best_j)
        rem.remove(best_j)
        total_D += best_d
        groups = best_ng
    return perm, total_D

def eval_family(F, n):
    H = math.log2(len(F))
    ps = [sum(1 for s in F if (s >> j) & 1) / len(F) for j in range(n)]
    p_desc = sorted(range(n), key=lambda j: -ps[j])
    p_asc = sorted(range(n), key=lambda j: ps[j])
    d_desc = eval_D_perm(F, p_desc) / H
    d_asc = eval_D_perm(F, p_asc) / H
    _, d_g = greedy_D_perm(F, n)
    d_greedy = d_g / H
    if n <= 6:
        all_d = [eval_D_perm(F, p) / H for p in itertools.permutations(range(n))]
        d_avg = sum(all_d) / len(all_d)
        d_min = min(all_d)
        d_max = max(all_d)
    else:
        rng = np.random.default_rng(0)
        samp = [eval_D_perm(F, list(rng.permutation(n))) / H for _ in range(120)]
        d_avg = sum(samp) / len(samp)
        d_min = min(samp + [d_greedy, d_desc, d_asc])
        d_max = max(samp + [d_greedy, d_desc, d_asc])
    return max(ps), d_desc, d_asc, d_greedy, d_avg, d_min, d_max

# 1. Test on Chain(L) below Cube(b) for various (L, b)
print("=== 1. Chain(L) below Cube(b) ===")
for b, L in [(3, 3), (3, 5), (4, 4), (4, 6)]:
    # n = b + L; Cube bits 0..b-1, Chain bits b..b+L-1.
    # Sets: all 2^b subsets of Cube (with all Chain bits 0), PLUS for t=1..L: all Cube bits = 1 and first t Chain bits = 1!
    n = b + L
    F = list(range(1 << b))
    cube_full = (1 << b) - 1
    for t in range(1, L + 1):
        chain_bits = ((1 << t) - 1) << b
        F.append(cube_full | chain_bits)
    pm, dd, da, dg, dav, dmi, dmx = eval_family(F, n)
    print(f"  b={b}, L={L} (|F|={len(F):2d}, p_max={pm:.4f}): desc={dd:+.5f}, asc={da:+.5f}, greedyD={dg:+.5f}, avg={dav:+.5f}, min={dmi:+.5f}, max={dmx:+.5f}")

# 2. Test on F_M = closure({(e_a, empty), (e_a, {a}), (e_a, [M])}) for M=2, 3, 4!
print("\n=== 2. F_M (Checkpoint 16 Greedy-D single-step counterexample!) ===")
for M in [2, 3, 4]:
    n = 2 * M
    gens = [0]
    full_B = ((1 << M) - 1) << M
    for a in range(M):
        ea = 1 << a
        gens.append(ea)
        gens.append(ea | (1 << (M + a)))
        gens.append(ea | full_B)
    F = uc_closure(gens)
    pm, dd, da, dg, dav, dmi, dmx = eval_family(F, n)
    print(f"  F_{M} (n={n}, |F|={len(F):3d}, p_max={pm:.4f}): desc={dd:+.5f}, asc={da:+.5f}, greedyD={dg:+.5f}, avg={dav:+.5f}, min={dmi:+.5f}, max={dmx:+.5f}")

# 3. Random separating UC families (n = 5, 6, 7)!
print("\n=== 3. Random separating UC families (600 families, n=5..7) ===")
rng = np.random.default_rng(77)
worst = {"desc": -9, "asc": -9, "greedyD": -9, "avg": -9, "min": -9}
worst_lowp = {"desc": -9, "asc": -9, "greedyD": -9, "avg": -9, "min": -9}
cnt = 0
for n in [5, 6, 7]:
    for _ in range(200):
        k_gens = int(rng.integers(3, n + 3))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k_gens)]
        F = uc_closure(gens)
        if len(F) < 4 or len(F) > 120: continue
        # Check separating
        sigs = [tuple(1 if (s >> j) & 1 else 0 for s in F) for j in range(n)]
        if len(set(sigs)) < n: continue
        cnt += 1
        pm, dd, da, dg, dav, dmi, dmx = eval_family(F, n)
        for k, v in [("desc", dd), ("asc", da), ("greedyD", dg), ("avg", dav), ("min", dmi)]:
            if v > worst[k]: worst[k] = v
            if pm < 0.65 and v > worst_lowp[k]: worst_lowp[k] = v
print(f"  Tested {cnt} separating UC families (n=5..7):")
print("  MAX D_pi/H (all):      ", {k: round(v, 5) for k, v in worst.items()})
print("  MAX D_pi/H (pmax<.65): ", {k: round(v, 5) for k, v in worst_lowp.items()})
