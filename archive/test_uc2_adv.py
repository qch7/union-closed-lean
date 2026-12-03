import math, itertools
from test_R_bound_general import compute_wp_weighted

def test_pair(name, f1, f2, n):
    uv = set(a | b for a in f1 for b in f2)
    rhs = math.log2(len(f1)) + math.log2(len(f2)) - math.log2(len(uv))
    p1 = [sum((x >> k) & 1 for x in f1) / len(f1) for k in range(n)]
    p2 = [sum((x >> k) & 1 for x in f2) / len(f2) for k in range(n)]
    # test natural orders + reversed
    orders = [
        ("0..n-1", list(range(n))),
        ("n-1..0", list(range(n-1, -1, -1))),
        ("desc(p1+p2)", sorted(range(n), key=lambda k: -(p1[k]+p2[k]))),
        ("desc(p1)", sorted(range(n), key=lambda k: -p1[k])),
        ("desc(p2)", sorted(range(n), key=lambda k: -p2[k])),
        ("interleaved", [x for pair in zip(range(n//2), range(n-1, n//2-1, -1)) for x in pair] + ([n//2] if n%2 else [])),
    ]
    res_str = []
    best_L = -1e9
    for oname, order in orders:
        w1, _, _ = compute_wp_weighted(f1, [1.0/len(f1)]*len(f1), order)
        w2, _, _ = compute_wp_weighted(f2, [1.0/len(f2)]*len(f2), order)
        L = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(n))
        if L > best_L: best_L = L
        res_str.append(f"{oname}:{L-rhs:+.4f}")
    # For n <= 6 also check ALL n! permutations!
    max_all = None
    if n <= 6:
        max_all = -1e9
        for perm in itertools.permutations(range(n)):
            w1, _, _ = compute_wp_weighted(f1, [1.0/len(f1)]*len(f1), perm)
            w2, _, _ = compute_wp_weighted(f2, [1.0/len(f2)]*len(f2), perm)
            L = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(n))
            if L > max_all: max_all = L
        res_str.append(f"ALL_MAX:{max_all-rhs:+.5f}")
    print(f"{name:28s} (|F1|={len(f1)},|F2|={len(f2)},|v|={len(uv)}, rhs={rhs:.4f}): " + " | ".join(res_str))

print("=== Testing Adversarial Opposite-Order Pairs on (UC-2) ===")
for n in [3, 4, 5, 6, 8, 12, 20]:
    # Chain 1: 0, {0}, {0,1}, ..., {0..n-1}
    f1 = [0] + [(1 << k) - 1 for k in range(1, n + 1)]
    # Chain 2 (reversed!): 0, {n-1}, {n-2,n-1}, ..., {0..n-1}
    full = (1 << n) - 1
    f2 = [0] + [full ^ ((1 << k) - 1) for k in range(n - 1, -1, -1)]
    test_pair(f"RevChains n={n}", f1, f2, n)

# Opposite chains WITHOUT empty set!
for n in [4, 6, 10]:
    f1 = [(1 << k) - 1 for k in range(1, n + 1)]
    full = (1 << n) - 1
    f2 = [full ^ ((1 << k) - 1) for k in range(n - 1, -1, -1)]
    test_pair(f"RevChains(no0) n={n}", f1, f2, n)

# Opposite ordinal sums of cubes: B1 > B2 in F1, B2 > B1 in F2!
for a in [2, 3, 4]:
    n = 2 * a
    B1 = (1 << a) - 1
    B2 = B1 << a
    # F1: all subsets of B1, plus B1 U (all subsets of B2)
    f1 = [x for x in range(1 << a)] + [B1 | (y << a) for y in range(1, 1 << a)]
    # F2: all subsets of B2, plus B2 U (all subsets of B1)
    f2 = [y << a for y in range(1 << a)] + [B2 | x for x in range(1, 1 << a)]
    test_pair(f"RevOrdinalCubes a={a}", f1, f2, n)
