import math, itertools, numpy as np

def D(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def eval_D_pi_dist(probs, n, pi):
    N = 1 << n
    total_D = 0.0
    groups = [(list(range(N)), 1.0)]
    for bit in pi:
        new_groups = []
        for idxs, _ in groups:
            g0 = [x for x in idxs if not ((x >> bit) & 1)]
            g1 = [x for x in idxs if ((x >> bit) & 1)]
            p0 = sum(probs[x] for x in g0)
            p1 = sum(probs[x] for x in g1)
            pt = p0 + p1
            if p0 > 1e-15 and p1 > 1e-15:
                total_D += pt * D(p1 / pt)
            if p0 > 1e-15: new_groups.append((g0, p0))
            if p1 > 1e-15: new_groups.append((g1, p1))
        groups = new_groups
    return total_D

# Generate all 3-bit UC families (|F| >= 1)
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    s = set(elems)
    if all((x | y) in s for x in elems for y in elems):
        uc3.append(elems)

print(f"Total 3-bit UC families (incl size 1): {len(uc3)}", flush=True)

# Find all UC pairs (G0, G1) with G0 U G1 subseteq G1!
pairs = []
for G0 in uc3:
    s0 = set(G0)
    for G1 in uc3:
        s1 = set(G1)
        if all((x | y) in s1 for x in G0 for y in G1):
            pairs.append((G0, G1))
print(f"Total 3-bit UC pairs with G0 U G1 <= G1: {len(pairs)}", flush=True)

# Test 1: For EVERY pair (G0, G1) and EVERY lambda in [0.05, 0.2, 0.35, 0.5, 0.8],
# does there exist a SINGLE pi such that D_pi((1-lam)U0 + lam U1) <= 0?
# AND compare D_pi((1-lam)U0 + lam U1) vs (1-lam)*D_pi(U0) + lam*D_pi(U1)!
perms3 = list(itertools.permutations(range(3)))
lams = [0.05, 0.2, 0.38, 0.5, 0.8]

fail_any_lam = 0
fail_common_lam = 0
max_min_D = -9.0
max_excess_over_conv = -9.0
worst_pair = None
worst_conv = None

for G0, G1 in pairs:
    u0 = np.zeros(8); u1 = np.zeros(8)
    for x in G0: u0[x] = 1.0 / len(G0)
    for x in G1: u1[x] = 1.0 / len(G1)
    # Check if there is a SINGLE pi working for ALL lams (including 0 and 1)!
    ok_all = False
    for pi in perms3:
        d0 = eval_D_pi_dist(u0, 3, pi)
        d1 = eval_D_pi_dist(u1, 3, pi)
        if d0 <= 1e-12 and d1 <= 1e-12:
            if all(eval_D_pi_dist((1-l)*u0 + l*u1, 3, pi) <= 1e-12 for l in lams):
                ok_all = True
                break
    if not ok_all:
        fail_common_lam += 1
    # Check for each lam individually: min_pi D_pi((1-lam)u0 + lam u1)
    for l in lams:
        mu = (1 - l) * u0 + l * u1
        vals = [eval_D_pi_dist(mu, 3, pi) for pi in perms3]
        mn = min(vals)
        if mn > max_min_D:
            max_min_D = mn; worst_pair = (G0, G1, l, mn)
        if mn > 1e-12:
            fail_any_lam += 1
    # Check convexity gap: D_pi(mu) - ((1-l)*D_pi(u0) + l*D_pi(u1)) when d0 <= 0 and d1 <= 0
    for pi in perms3:
        d0 = eval_D_pi_dist(u0, 3, pi)
        d1 = eval_D_pi_dist(u1, 3, pi)
        if d0 <= 1e-12 and d1 <= 1e-12:
            for l in lams:
                dm = eval_D_pi_dist((1-l)*u0 + l*u1, 3, pi)
                ex = dm - ((1-l)*d0 + l*d1)
                if ex > max_excess_over_conv:
                    max_excess_over_conv = ex; worst_conv = (G0, G1, pi, l, d0, d1, dm)

print(f"TEST 1 (ALL {len(pairs)} 3-bit UC pairs x 5 lambdas):", flush=True)
print(f"  Violations of exists pi: D_pi((1-lam)U0 + lam U1) <= 0  : {fail_any_lam} (max min_pi = {max_min_D:+.8f})", flush=True)
if worst_pair: print(f"    worst: {worst_pair}")
print(f"  Pairs lacking ONE pi working for ALL lam in [0,1]       : {fail_common_lam} / {len(pairs)}", flush=True)
print(f"  Max excess D_pi(mix) - [(1-l)D_pi(U0)+l D_pi(U1)] (d0,d1<=0): {max_excess_over_conv:+.8f}", flush=True)
if worst_conv: print(f"    worst_conv: G0={worst_conv[0]}, G1={worst_conv[1]}, pi={worst_conv[2]}, l={worst_conv[3]}, d0={worst_conv[4]:+.5f}, d1={worst_conv[5]:+.5f}, dm={worst_conv[6]:+.5f}")

# TEST 2: What about ARBITRARY non-negative integer weights / projections of UC families?
# Specifically, test random K-bit projections of 5-bit UC families (i.e. weighted UC families with weights = fiber sizes)!
print("\n=== TEST 2: RANDOM WEIGHTED MIXTURES OF 3-BIT UC FAMILIES (PROJECTIONS OF HIGHER-DIM UC!) ===", flush=True)
# Actually: if F subseteq {0,1}^{3+m} is UC, its projection onto 3 bits has weights w(x) = |fiber(x)|.
# What property do the weights w(x) satisfy?
# Wait: for ANY x, y in supp(w), fiber(x) U fiber(y) subseteq fiber(x | y), so w(x | y) >= max(w(x), w(y))!!
# EVEN STRONGER: w(x | y) >= |fiber(x) U_pw fiber(y)|!
# Let's check if ANY positive weight function w on a 3-bit UC family F satisfying w(x|y) >= max(w(x), w(y)) (i.e. MONOTONE!) has min_pi D_pi(w) <= 0!
rng = np.random.default_rng(42)
mono_viols = 0; max_mono_D = -9.0; worst_mono = None
for trial in range(3000):
    F = uc3[rng.integers(len(uc3))]
    if len(F) < 2: continue
    # Generate random monotone weights on F: w(x) = sum_{y <= x, y in F} exp(N(0, 2))
    raw = np.exp(rng.normal(0, 2.0, size=len(F)))
    w = np.zeros(8)
    for i, x in enumerate(F):
        # ensure w(x) >= max_{y < x} w(y)
        w[x] = sum(raw[j] for j, y in enumerate(F) if (y & x) == y)
    w /= w.sum()
    mn = min(eval_D_pi_dist(w, 3, pi) for pi in perms3)
    if mn > max_mono_D:
        max_mono_D = mn; worst_mono = (F, np.round(w[F], 4), mn)
    if mn > 1e-12:
        mono_viols += 1
print(f"  3000 random MONOTONE weights on 3-bit UC families: violations = {mono_viols}, max min_pi D_pi = {max_mono_D:+.8f}", flush=True)
if worst_mono: print(f"    worst monotone: F={worst_mono[0]}, w={worst_mono[1]}, min_D={worst_mono[2]:+.6f}")
