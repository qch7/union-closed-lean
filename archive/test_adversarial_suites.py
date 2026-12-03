import numpy as np
import math
import random
import time

def eval_superlevel_integral(fam_arr, n):
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0, []
    H_total = math.log2(N)
    counts = np.array([np.count_nonzero((fam_arr >> b) & 1) for b in range(n)], dtype=np.int64)
    uniq_cnts = sorted(set(int(c) for c in counts if c > 0), reverse=True)
    if not uniq_cnts:
        return 0.0, 0.0, 0.0, []
    max_p = uniq_cnts[0] / N
    min_pos_p = uniq_cnts[-1] / N
    mask = 0
    integral = 0.0
    for idx, c in enumerate(uniq_cnts):
        for b in range(n):
            if counts[b] == c:
                mask |= (1 << b)
        next_c = uniq_cnts[idx + 1] if idx + 1 < len(uniq_cnts) else 0
        dt = (c - next_c) / N
        proj = fam_arr & mask
        _, cnt_vals = np.unique(proj, return_counts=True)
        probs = cnt_vals / N
        H_S = float(-np.sum(probs * np.log2(probs)))
        integral += dt * H_S
    return integral / H_total, max_p, min_pos_p, counts / N

def union_closure_fast(gens):
    fam = set()
    for g in gens:
        if g not in fam:
            to_add = {g}
            for x in fam:
                to_add.add(x | g)
            fam |= to_add
    return fam

# 1. Test Renaud-Fitina / colex-like families R(N):
# Wait: in 2^[m], the LAST N elements in squashed / colex order?
# Actually, let's check: take the FIRST N elements of 2^[m] in REVERSE bit order?
# Wait: if we order 0..(2^m - 1) as integers, is {2^m - N, ..., 2^m - 1} union-closed?
# Check: if x >= T and y >= T, is (x | y) >= T? YES! Because x | y >= max(x, y) >= T!!
# Wait: that doesn't contain 0! What if we add 0? {0} U {2^m - N + 1, ..., 2^m - 1} IS ALWAYS UNION-CLOSED!!
# AND even better: what is the Renaud-Fitina family R(N)?
# Recursively: R(1) = {0}; R(2) = {0, 1};
# For N >= 3: let k = largest power of 2 < N? Wait: for Conway a(N):
# Let's test BOTH {0} U {2^m - k, ..., 2^m - 1} AND recursive R(N) AND arbitrary initial/final segments in colex/lex/revlex!
print("=== 1. Testing Threshold Families {0} U {T, ..., 2^m - 1} & Weight-Threshold Families ===")
min_sc = 1.0
for m in range(3, 11):
    M = 1 << m
    step = 1 if m <= 8 else max(1, M // 120)
    for T in range(1, M - 1, step):
        fam = [0] + list(range(T, M))
        arr = np.array(fam, dtype=np.int64)
        sc, mp, minp, ps = eval_superlevel_integral(arr, m)
        if sc < min_sc:
            min_sc = sc
            print(f"  [THRESH MIN] m={m}, T={T}, |F|={len(fam)}: score={sc:.8f}, mp={mp:.5f}, minp={minp:.5f}")

# 2. Test Renaud-Fitina exact recursive family R(N):
# R(N) uses: if N = 2^m, cube; else split N = b + a where b = N - a(N)??
# Actually, in Renaud-Fitina (1993) "On union-closed families of sets":
# Define order on 2^[n]: order subsets by: A < B iff max(A \Delta B) in B (colex), NO:
# For R(63) = 2^[6] \ {{6}}: notice {6} = 32, and all sets != 32 are included!
# More generally, take 2^[m] minus the FIRST r nonempty sets of a downset?
# Wait: if D is ANY set of singletons/2-sets? Even better: take F = {0} U U where U is ANY upset of 2^[m]!
print("\n=== 2. Testing F = {0} U Upset(2^[m]) and F = G_0 U Upset(2^[m]) ===")
random.seed(7)
for m in range(4, 11):
    M = 1 << m
    for trial in range(80):
        # Generate random upset by picking random minimal elements
        n_mins = random.randint(2, min(20, m * 3))
        mins = [random.randint(1, M - 1) for _ in range(n_mins)]
        # Upset = all x such that some min_el is subset of x
        upset = [0]
        for x in range(1, M):
            for mn in mins:
                if (x & mn) == mn:
                    upset.append(x)
                    break
        if len(upset) <= 2:
            continue
        arr = np.array(upset, dtype=np.int64)
        sc, mp, minp, ps = eval_superlevel_integral(arr, m)
        if sc < min_sc:
            min_sc = sc
            print(f"  [UPSET+0 MIN] m={m}, |F|={len(upset)}: score={sc:.8f}, mp={mp:.5f}, minp={minp:.5f}")

# 3. Test Poonen's famous family (1992) where unique smallest set's elements all have freq < 1/2!
# In Poonen (1992) / Bruhn-Schaudt (2011) Theorem/Example:
# Take ground set U = {a,b,c} U {1,...,k} (actually Poonen's family on 7 elements or 8 elements):
# Construct: F_Poonen = {0, {1,2,3}} U {S subset U : |S cap {4,5,6,7}| >= 2} ... wait, check exact Poonen construction!
# Wait: take ANY small set S0 (say {0,1,2}) and let F = {0, S0} U Upset_not_containing_S0_subsets!
# More generally: F = {0, A_1, ..., A_r} (closed under union) U {S : |S cap B| >= t}
print("\n=== 3. Testing Poonen-style Families: F = UC_small U {S : |S cap B| >= t} ===")
for a in range(2, 6): # elements in A
    for b in range(2, 8): # elements in B
        n = a + b
        if n > 12:
            continue
        A_mask = (1 << a) - 1
        B_mask = ((1 << b) - 1) << a
        for t in range(1, b + 1):
            # Upset = all S with popcount(S & B_mask) >= t
            U = [s for s in range(1 << n) if (s & B_mask).bit_count() >= t]
            # Base UC family on A: either {0, A_mask}, or {0} U {S subset A : |S| >= s0}, or 2^A
            bases = [
                [0, A_mask],
                list(range(1 << a)),
                [0] + [s for s in range(1, 1 << a) if s.bit_count() >= max(2, a - 1)],
            ]
            for base in bases:
                F = set(base) | set(U)
                arr = np.fromiter(F, dtype=np.int64)
                sc, mp, minp, ps = eval_superlevel_integral(arr, n)
                if sc < min_sc:
                    min_sc = sc
                    print(f"  [POONEN MIN] a={a},b={b},t={t},|F|={len(F)}: score={sc:.8f}, mp={mp:.5f}, minp={minp:.5f}")

# 4. Test F = F0 U {S subset [n] : S cap {k..n-1} != 0} for diverse F0 (chains, stars, cubes, random UC)
print("\n=== 4. Testing F = F0 U (nonempty on [m] x 2^[k]) ===")
for k in range(3, 9):
    for m in range(1, 4):
        n = k + m
        if n > 11:
            continue
        top_part = [s for s in range(1 << n) if (s >> k) != 0]
        # Various F0 on [k]:
        # (a) chain of length k+1
        chain = [0] + [(1 << j) - 1 for j in range(1, k + 1)]
        # (b) {0, all-ones}
        two = [0, (1 << k) - 1]
        # (c) 2^[k-1] U {full}
        half_plus = list(range(1 << (k - 1))) + [(1 << k) - 1]
        # (d) {0} U {S subset [k] : |S| >= r}
        f0_list = [chain, two, half_plus]
        for r in range(2, k):
            f0_list.append([0] + [s for s in range(1, 1 << k) if s.bit_count() >= r])
        for idx, f0 in enumerate(f0_list):
            F = set(f0) | set(top_part)
            arr = np.fromiter(F, dtype=np.int64)
            sc, mp, minp, ps = eval_superlevel_integral(arr, n)
            if sc < min_sc:
                min_sc = sc
                print(f"  [F0+TOP MIN] k={k},m={m},idx={idx},|F|={len(F)}: score={sc:.8f}, mp={mp:.5f}, minp={minp:.5f}")

# 5. Test NON-DISTRIBUTIVE LATTICES (M_k, N_5, products, gluings, projective geometries, crowns!)
print("\n=== 5. Testing Non-Distributive Lattices & Crowns & Products ===")
# M_k: {0, all (k-1)-subsets, full}
for k in range(3, 11):
    full = (1 << k) - 1
    Mk = [0, full] + [full ^ (1 << i) for i in range(k)]
    arr = np.array(Mk, dtype=np.int64)
    sc, mp, minp, ps = eval_superlevel_integral(arr, k)
    if sc < 0.52:
        print(f"  M_{k}: score={sc:.8f}, mp={mp:.5f}")
# N_5: pentagon on 3 elements: {0, {0}, {0,1}, {2}, {0,1,2}} = [0, 1, 3, 4, 7]
N5 = [0, 1, 3, 4, 7]
# Product of N_5 x N_5 x N_5 (n=9, |F|=125)
def prod_uc(F1, n1, F2):
    return [a | (b << n1) for a in F1 for b in F2]
N5_2 = prod_uc(N5, 3, N5)
N5_3 = prod_uc(N5_2, 6, N5)
for name, fam, n in [("N5", N5, 3), ("N5^2", N5_2, 6), ("N5^3", N5_3, 9)]:
    sc, mp, minp, ps = eval_superlevel_integral(np.array(fam, dtype=np.int64), n)
    print(f"  {name}: score={sc:.8f}, mp={mp:.5f}, minp={minp:.5f}")

# 6. Test Subsets of 2^[n] obtained by removing an ENTIRE union-free set / antichain / small sets!
# Wait: ANY subset D of 2^[n] such that NO element of D is a union of two elements of 2^[n] \ D!
# E.g., D = {all singletons of S} U {some 2-sets of S whose singletons are in D}!
# Equivalently: 2^[n] \ D where D is ANY family of nonempty subsets of [k] such that 2^[k] \ D is UC!
# Already covered by Part 4! What if D contains sets that touch BOTH [k] and [n]\[k]?
# Wait: ANY downset-with-empty-excluded? No, if D is a downset minus {0}, then 2^[n] \ D is {0} U Upset (covered by Part 2!).
print("\nGlobal min across all 5 adversarial suites:", min_sc)
