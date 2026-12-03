import math, random, itertools

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def compute_wp(fam, order):
    m = len(fam)
    p = {}
    w = {}
    pref = 0
    for idx in order:
        bit = 1 << idx
        ones = sum(1 for x in fam if x & bit)
        p[idx] = ones / m
        grp_tot = {}
        grp_one = {}
        for x in fam:
            k = x & pref
            grp_tot[k] = grp_tot.get(k, 0) + 1
            if x & bit:
                grp_one[k] = grp_one.get(k, 0) + 1
        wi = 0.0
        for k, tot in grp_tot.items():
            o = grp_one.get(k, 0)
            if 0 < o < tot:
                wi += (tot / m) * h_bin(o / tot)
        w[idx] = wi
        pref |= bit
    return w, p

print("=== TEST A: EXHAUSTIVE ALL ARBITRARY SUBSETS F subseteq 2^{[n]} (F1 = F2 = F) ===")
for n in [2, 3]:
    N = 1 << n
    min_diff = 1e9
    worst = None
    for mask in range(1, 1 << N):
        fam = [x for x in range(N) if (mask >> x) & 1]
        m = len(fam)
        # pointwise union F v F
        uv = set()
        for a in fam:
            for b in fam:
                uv.add(a | b)
        rhs = 2 * math.log2(m) - math.log2(len(uv))
        # By Theorem 1, max_pi 2*Phi(F; pi) is achieved at desc(p)!
        p = [sum((x >> i) & 1 for x in fam) / m for i in range(n)]
        order = sorted(range(n), key=lambda i: -p[i])
        w, _ = compute_wp(fam, order)
        lhs = 2 * sum(w[i] * p[i] for i in range(n))
        diff = lhs - rhs
        if diff < min_diff:
            min_diff = diff
            worst = (fam, len(uv), lhs, rhs, diff)
    print(f"  n={n} ALL {1<<N} arbitrary F: min (2*Phi(F) - log2(|F|^2/|FvF|)) = {min_diff:+.10f} | worst={worst}")

print("\n=== TEST B: EXHAUSTIVE ALL PAIRS (F1, F2) OF ARBITRARY SUBSETS ON n=2 & RANDOM ON n=3,4,5 ===")
# n=2 exhaustive (15*16/2 = 120 pairs)
fams2 = [[x for x in range(4) if (mask >> x) & 1] for mask in range(1, 16)]
min_d2 = 1e9
worst2 = None
for i in range(len(fams2)):
    for j in range(i, len(fams2)):
        f1, f2 = fams2[i], fams2[j]
        uv = set(a | b for a in f1 for b in f2)
        rhs = math.log2(len(f1)) + math.log2(len(f2)) - math.log2(len(uv))
        best_L = -1e9
        for perm in [(0,1), (1,0)]:
            w1, p1 = compute_wp(f1, perm)
            w2, p2 = compute_wp(f2, perm)
            L = sum(w1[k]*p2[k] + w2[k]*p1[k] for k in range(2))
            if L > best_L: best_L = L
        if best_L - rhs < min_d2:
            min_d2 = best_L - rhs
            worst2 = (f1, f2, len(uv), best_L, rhs, best_L - rhs)
print(f"  n=2 ALL 120 arbitrary pairs: min = {min_d2:+.10f} | worst={worst2}")

# Also test ARBITRARY F (F1=F2=F) on n=4, 5, 6 (random + adversarial down-sets + slices!)
random.seed(7)
for n in [4, 5, 6]:
    min_d = 1e9
    worst = None
    # test slices (all k-sets), down-sets (<= k sets), random families
    candidates = []
    for k in range(1, n):
        candidates.append([x for x in range(1<<n) if bin(x).count('1') == k])
        candidates.append([x for x in range(1<<n) if bin(x).count('1') <= k])
    for _ in range(1000):
        sz = random.randint(2, min(40, (1<<n)-1))
        candidates.append(random.sample(range(1<<n), sz))
    for fam in candidates:
        m = len(fam)
        uv = set()
        for a in fam:
            for b in fam:
                uv.add(a | b)
        rhs = 2 * math.log2(m) - math.log2(len(uv))
        p = [sum((x >> i) & 1 for x in fam) / m for i in range(n)]
        order = sorted(range(n), key=lambda i: -p[i])
        w, _ = compute_wp(fam, order)
        lhs = 2 * sum(w[i] * p[i] for i in range(n))
        if lhs - rhs < min_d:
            min_d = lhs - rhs
            worst = (m, len(uv), lhs, rhs, lhs - rhs, fam[:6])
    print(f"  n={n} arbitrary F (slices, down-sets, 1000 random): min = {min_d:+.10f} | worst={worst}")
