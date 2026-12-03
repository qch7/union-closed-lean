import math, random

def D(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def exact_avg_D(F, n):
    m = len(F)
    if m <= 1: return 0.0
    H = math.log2(m)
    memo = {}
    def rec(sub):
        k = len(sub)
        if k <= 1: return 0.0
        or_m = 0; and_m = (1 << n) - 1
        for x in sub:
            or_m |= x; and_m &= x
        diff = or_m ^ and_m
        if diff == 0: return 0.0
        if sub in memo: return memo[sub]
        v = diff; tot = 0.0; cnt = 0
        while v:
            lsb = v & -v; v ^= lsb; cnt += 1
            s0 = tuple(x for x in sub if not (x & lsb))
            s1 = tuple(x for x in sub if (x & lsb))
            p = len(s1) / k
            tot += D(p) + (1.0 - p) * rec(s0) + p * rec(s1)
        res = tot / cnt
        memo[sub] = res
        return res
    return rec(tuple(sorted(F))) / H

def build_exp_chain(a_seq):
    L = len(a_seq) - 1
    a0 = a_seq[0]
    n = a0 + L
    F = []
    for k, ak in enumerate(a_seq):
        c_mask = ((1 << k) - 1) << a0
        one_cube = ((1 << a0) - 1) ^ ((1 << ak) - 1)
        base = c_mask | one_cube
        for sub in range(1 << ak):
            F.append(base | sub)
    return F, n

def is_uc(F):
    S = set(F)
    return all((x | y) in S for x in F for y in F)

def is_sep(F, n):
    cols = set()
    for i in range(n):
        col = tuple((x >> i) & 1 for x in F)
        if all(c == 0 for c in col) or all(c == 1 for c in col): return False
        if col in cols: return False
        cols.add(col)
    return True

F_chk, n_chk = build_exp_chain([4, 3, 2, 1, 0])
assert is_uc(F_chk) and is_sep(F_chk, n_chk)
print(f"Verified [4,3,2,1,0]: n={n_chk}, |F|={len(F_chk)}, 100% UC & Separating!")

def mc_exp_chain(a_seq, trials=2000, seed=42):
    L = len(a_seq) - 1
    a0 = a_seq[0]
    w_init = [2.0 ** (ak - a0) for ak in a_seq]
    W_tot = sum(w_init)
    H = a0 + math.log2(W_tot)
    rng = random.Random(seed)
    items = [(0, j) for j in range(L)] + [(1, b) for b in range(a0)]
    tot_D = 0.0
    # Precompute CDF for sampling K
    cdf = []
    acc = 0.0
    for wi in w_init:
        acc += wi / W_tot
        cdf.append(acc)
    import bisect
    for _ in range(trials):
        rng.shuffle(items)
        K = bisect.bisect_left(cdf, rng.random())
        if K > L: K = L
        x_cube = [1 if a_seq[K] <= b else rng.randrange(2) for b in range(a0)]
        lo, hi = 0, L
        cur_w = w_init.copy()
        for kind, idx in items:
            if lo > hi: break
            if kind == 0:
                if idx < lo or idx >= hi: continue
                W0 = sum(cur_w[lo : idx + 1])
                W1 = sum(cur_w[idx + 1 : hi + 1])
                if W0 > 0.0 and W1 > 0.0:
                    tot_D += D(W1 / (W0 + W1))
                if K >= idx + 1: lo = idx + 1
                else: hi = idx
            else:
                b = idx
                W0 = 0.0; W1 = 0.0
                for k in range(lo, hi + 1):
                    if a_seq[k] <= b: W1 += cur_w[k]
                    else:
                        half = 0.5 * cur_w[k]
                        W0 += half; W1 += half
                if W0 > 0.0 and W1 > 0.0:
                    tot_D += D(W1 / (W0 + W1))
                if x_cube[b] == 0:
                    while hi >= lo and a_seq[hi] <= b: hi -= 1
                    for k in range(lo, hi + 1): cur_w[k] *= 0.5
                else:
                    for k in range(lo, hi + 1):
                        if a_seq[k] > b: cur_w[k] *= 0.5
    return (tot_D / trials) / H, H

bf = exact_avg_D(F_chk, n_chk)
mc_v, _ = mc_exp_chain([4,3,2,1,0], trials=15000, seed=1)
print(f"Cross-check [4,3,2,1,0]: BF={bf:+.6f}, path-MC={mc_v:+.6f}\n")

# WAIT A SECOND! Look at the power-law weight w(k) = 2^{a_k} ~ 1/k!
# If a_k = floor(a0 - log2(k+1)) for k = 0..2^{a0}-1:
#   Sum of w(k) = sum_{k=1}^{2^{a0}} 2^{a0}/k ~ a0 * 2^{a0} * ln 2!
#   Notice that on ANY dyadic scale [2^r, 2^{r+1}], the weight is CONSTANT (~ 2^{a0})!
#   And on ANY interval [0, R], the weight is skewed toward 0, with log(R) scales!
#   EVEN BETTER: What if we optimize a_seq directly? Let's test power-laws AND step-functions!
tests = [
    ("a0=10, step 1, rep=1",   [10 - k for k in range(11)]),
    ("a0=10, step 1, rep=20",  [10 - (k // 20) for k in range(220)]),
    ("a0=20, step 1, rep=20",  [20 - (k // 20) for k in range(420)]),
    ("a0=20, step 2, rep=20",  [20 - 2*(k // 20) for k in range(220)]),
    ("Power a0=8,  p=1.0, L=256",  [max(0, int(8  - 1.0*math.log2(k+1))) for k in range(257)]),
    ("Power a0=10, p=1.0, L=1024", [max(0, int(10 - 1.0*math.log2(k+1))) for k in range(1025)]),
    ("Power a0=12, p=1.0, L=2048", [max(0, int(12 - 1.0*math.log2(k+1))) for k in range(2049)]),
    ("Power a0=10, p=1.2, L=1024", [max(0, int(10 - 1.2*math.log2(k+1))) for k in range(1025)]),
    ("Power a0=10, p=0.8, L=1024", [max(0, int(10 - 0.8*math.log2(k+1))) for k in range(1025)]),
    ("Power a0=8,  p=1.2, L=512",  [max(0, int(8  - 1.2*math.log2(k+1))) for k in range(513)]),
    ("Power a0=6,  p=1.0, L=128",  [max(0, int(6  - 1.0*math.log2(k+1))) for k in range(129)]),
    ("Power a0=4,  p=1.0, L=64",   [max(0, int(4  - 1.0*math.log2(k+1))) for k in range(65)]),
    # Super-fast power law / Zipf:
    ("Zipf a0=8,  p=2.0, L=512",   [max(0, int(8  - 2.0*math.log2(k+1))) for k in range(513)]),
    ("Zipf a0=10, p=2.0, L=1024",  [max(0, int(10 - 2.0*math.log2(k+1))) for k in range(1025)]),
    ("Zipf a0=10, p=1.5, L=1024",  [max(0, int(10 - 1.5*math.log2(k+1))) for k in range(1025)]),
    # Dyadic blocks: level r has 2^r copies of cube(a0 - r) -> equal weight per dyadic scale!
    ("Dyadic a0=10 (equal wt per scale, L=1023)", [10 - r for r in range(11) for _ in range(1 << r)]),
    ("Dyadic a0=12 (equal wt per scale, L=4095)", [12 - r for r in range(13) for _ in range(1 << r)]),
    # Skewed dyadic: level r has 4^r copies of cube(a0 - 2r)?
    ("SkewDyadic 3^r of a0-r (a0=7)", [7 - r for r in range(8) for _ in range(3 ** r)]),
    ("SkewDyadic 2^r of a0-2r (a0=12)", [12 - 2*r for r in range(7) for _ in range(1 << r)]),
    ("SkewDyadic 4^r of a0-r (a0=5)", [5 - r for r in range(6) for _ in range(4 ** r)]),
]
for name, a_seq in tests:
    val, H = mc_exp_chain(a_seq, trials=1200, seed=7)
    print(f"  {name:44s}: n={a_seq[0]+len(a_seq)-1:4d}, H={H:6.2f}, avgD/H = {val:+.5f}")
