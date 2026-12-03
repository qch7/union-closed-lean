import math, random, itertools
from test_R_bound_general import h_bin, uc_closure, compute_wp_weighted

def all_uc_families(n):
    # Enumerate all UC families on n elements containing 0 (for n=3: fast!)
    # Actually for n=3 there are only 2^7 = 128 subsets containing 0!
    fams = []
    for mask in range(1, 1 << ((1 << n) - 1)):
        # bit k (0..2^n-2) represents set k+1
        sets = [0] + [k + 1 for k in range((1 << n) - 1) if (mask >> k) & 1]
        s_set = set(sets)
        ok = True
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                if (sets[i] | sets[j]) not in s_set:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            fams.append(sets)
    return fams

print("=== TEST 1: EXHAUSTIVE ALL PAIRS OF UC FAMILIES ON n=3 (contains 0) ===")
fams3 = all_uc_families(3)
print(f"Found {len(fams3)} UC families on n=3 (with empty set).")
perms3 = list(itertools.permutations(range(3)))

min_best_pi = 1e9
min_worst_pi = 1e9
min_sum_p_pi = 1e9
worst_pair = None
worst_pair_sum_p = None

# Precompute w, p for each family and each perm
cache3 = []
for f in fams3:
    m = len(f)
    p = [sum((x >> i) & 1 for x in f) / m for i in range(3)]
    w_by_perm = {}
    for perm in perms3:
        w, _, _ = compute_wp_weighted(f, [1.0/m]*m, perm)
        w_by_perm[perm] = w
    cache3.append((f, m, p, w_by_perm))

for i in range(len(cache3)):
    f1, m1, p1, w1p = cache3[i]
    for j in range(i, len(cache3)):
        f2, m2, p2, w2p = cache3[j]
        # pointwise union f1 v f2
        uv = set()
        for a in f1:
            for b in f2:
                uv.add(a | b)
        rhs = math.log2(m1) + math.log2(m2) - math.log2(len(uv))
        best_L = -1e9
        worst_L = 1e9
        for perm in perms3:
            w1 = w1p[perm]
            w2 = w2p[perm]
            L = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(3))
            if L > best_L: best_L = L
            if L < worst_L: worst_L = L
        # Also test order by descending p1 + p2!
        ord_sum = tuple(sorted(range(3), key=lambda k: -(p1[k] + p2[k])))
        L_sum = sum(w1p[ord_sum][k]*p2[k] + w2p[ord_sum][k]*p1[k] for k in range(3))

        if best_L - rhs < min_best_pi:
            min_best_pi = best_L - rhs
            worst_pair = (f1, f2, len(uv), best_L, rhs)
        if worst_L - rhs < min_worst_pi:
            min_worst_pi = worst_L - rhs
        if L_sum - rhs < min_sum_p_pi:
            min_sum_p_pi = L_sum - rhs
            worst_pair_sum_p = (f1, f2, len(uv), L_sum, rhs)

print(f"n=3 EXHAUSTIVE ({len(fams3)*(len(fams3)+1)//2} pairs):")
print(f"  min (max_pi L - rhs)     = {min_best_pi:+.10f}")
print(f"  min (L[desc p1+p2] - rhs)= {min_sum_p_pi:+.10f}")
print(f"  min (min_pi L - rhs)     = {min_worst_pi:+.10f}")
if min_best_pi < -1e-9:
    print("  COUNTEREXAMPLE (max_pi):", worst_pair)
if min_sum_p_pi < -1e-9:
    print("  COUNTEREXAMPLE (desc p1+p2):", worst_pair_sum_p)

print("\n=== TEST 2: 2000 RANDOM PAIRS OF UC FAMILIES ON n=4, 5, 6 ===")
random.seed(123)
for n in [4, 5, 6]:
    min_sum = 1e9
    min_best = 1e9
    worst_ex = None
    for trial in range(600):
        g1 = [random.randint(1, (1<<n)-1) for _ in range(random.randint(2, n+2))]
        g2 = [random.randint(1, (1<<n)-1) for _ in range(random.randint(2, n+2))]
        f1 = uc_closure(g1)
        f2 = uc_closure(g2)
        if len(f1) > 64 or len(f2) > 64:
            continue
        uv = set()
        for a in f1:
            for b in f2:
                uv.add(a | b)
        rhs = math.log2(len(f1)) + math.log2(len(f2)) - math.log2(len(uv))
        p1 = [sum((x >> k) & 1 for x in f1) / len(f1) for k in range(n)]
        p2 = [sum((x >> k) & 1 for x in f2) / len(f2) for k in range(n)]
        # test 3 natural orders: desc(p1+p2), desc(p1), desc(p2)
        best_L = -1e9
        for key_fn in [lambda k: -(p1[k]+p2[k]), lambda k: -p1[k], lambda k: -p2[k]]:
            order = sorted(range(n), key=key_fn)
            w1, _, _ = compute_wp_weighted(f1, [1.0/len(f1)]*len(f1), order)
            w2, _, _ = compute_wp_weighted(f2, [1.0/len(f2)]*len(f2), order)
            L = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(n))
            if L > best_L: best_L = L
        ord_s = sorted(range(n), key=lambda k: -(p1[k]+p2[k]))
        w1, _, _ = compute_wp_weighted(f1, [1.0/len(f1)]*len(f1), ord_s)
        w2, _, _ = compute_wp_weighted(f2, [1.0/len(f2)]*len(f2), ord_s)
        L_s = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(n))
        if L_s - rhs < min_sum:
            min_sum = L_s - rhs
        if best_L - rhs < min_best:
            min_best = best_L - rhs
            worst_ex = (len(f1), len(f2), len(uv), best_L, rhs, f1[:8], f2[:8])
    print(f"  n={n}: min(best_3_orders - rhs) = {min_best:+.8f}, min(desc(p1+p2) - rhs) = {min_sum:+.8f}")
    if min_best < -1e-9:
        print(f"    COUNTEREXAMPLE: {worst_ex}")
