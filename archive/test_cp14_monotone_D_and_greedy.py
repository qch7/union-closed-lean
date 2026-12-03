import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def D_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def eval_D_pi_dist(probs, n, pi):
    N = 1 << n
    total_D = 0.0
    groups = [list(range(N))]
    for bit in pi:
        new_groups = []
        for idxs in groups:
            g0 = [x for x in idxs if not ((x >> bit) & 1)]
            g1 = [x for x in idxs if ((x >> bit) & 1)]
            p0 = sum(probs[x] for x in g0)
            p1 = sum(probs[x] for x in g1)
            pt = p0 + p1
            if p0 > 1e-15 and p1 > 1e-15:
                total_D += pt * D_s(p1 / pt)
            if p0 > 1e-15: new_groups.append(g0)
            if p1 > 1e-15: new_groups.append(g1)
        groups = new_groups
    return total_D

# ==============================================================================
# PART 1: ADVERSARIAL TEST OF CONJECTURE M (MONOTONE-WEIGHTED UC FAMILIES)
# On 3-bit and 4-bit UC families, try to MAXIMIZE min_{pi in S_n} D_pi(F, w)
# over ALL monotone non-decreasing weights w: F -> R_{>0} (x <= y => w(x) <= w(y))!
# ==============================================================================
print("=== PART 1: ADVERSARIAL SEARCH ON CONJECTURE M (MONOTONE WEIGHTS ON 3-BIT & 4-BIT UC) ===", flush=True)

def test_monotone_adversarial(F, n, trials=80):
    """Try random extreme monotone weights (including {0,1} up-sets, power-law, and Nelder-Mead / hill-climb)
    to maximize min_pi D_pi(F, w) over monotone w on F!"""
    m = len(F)
    N = 1 << n
    # Build up-set basis: for each x in F, indicator of {y in F : x <= y}
    upsets = np.zeros((m, m))
    for i, x in enumerate(F):
        for j, y in enumerate(F):
            if (x & y) == x:
                upsets[i, j] = 1.0
    perms = list(itertools.permutations(range(n)))
    rng = np.random.default_rng(123)
    best_mn = -9.0; best_w = None
    # Note: ANY monotone w on a poset is NOT necessarily a conic comb of principal upsets,
    # Wait: every monotone w on a poset IS a conic combination of ALL upper sets (antichain upsets)!
    # Even simpler: generate random monotone w via iterative max-propagation from random log-values!
    for t in range(trials):
        if t < m:
            # principal upset
            wF = upsets[t].copy() + 1e-6
        elif t < 2 * m:
            # complement of principal downset + tiny eps
            wF = np.ones(m)
            for j, y in enumerate(F):
                if (y & F[t - m]) == y: wF[j] = 1e-4
        else:
            raw = np.exp(rng.normal(0, 3.0, size=m))
            # Enforce monotonicity: w(y) = max_{x <= y} raw(x)  OR  sum_{x <= y} raw(x)
            if t % 2 == 0:
                wF = np.array([max(raw[i] for i, x in enumerate(F) if (x & y) == x) for y in F])
            else:
                wF = np.array([sum(raw[i] for i, x in enumerate(F) if (x & y) == x) for y in F])
        wF /= wF.sum()
        probs = np.zeros(N)
        for j, y in enumerate(F): probs[y] = wF[j]
        mn = min(eval_D_pi_dist(probs, n, pi) for pi in perms)
        if mn > best_mn:
            best_mn = mn; best_w = wF.copy()
    return best_mn, best_w

# Generate ALL 3-bit UC families
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    s = set(elems)
    if all((x | y) in s for x in elems for y in elems):
        uc3.append(elems)

max_m3 = -9.0; w3 = None; viol3 = 0
for F in uc3:
    mn, wF = test_monotone_adversarial(F, 3, trials=80)
    if mn > max_m3: max_m3 = mn; w3 = (F, np.round(wF, 4), mn)
    if mn > 1e-9: viol3 += 1
print(f"  ALL {len(uc3)} 3-bit UC families (x80 adversarial monotone weights): viol={viol3}, max(min_pi D_pi)={max_m3:+.8f}", flush=True)
if w3: print(f"    worst 3-bit: F={w3[0]}, w={w3[1]}, min_D={w3[2]:+.8f}", flush=True)

# Now test 200 diverse 4-bit UC families (including random closures + classic hard ones)!
def uc_closure(gens):
    s = set(gens)
    while True:
        add = set()
        lst = list(s)
        for i in range(len(lst)):
            for j in range(i, len(lst)):
                u = lst[i] | lst[j]
                if u not in s: add.add(u)
        if not add: break
        s |= add
    return sorted(s)

rng = np.random.default_rng(77)
uc4_set = {
    tuple(range(16)),
    (0, 1, 3, 7, 15),
    (0,1,2,3,4,5,6,7,15),
    (0,1,3,7,12,13,14,15),
    tuple(uc_closure([0,1,2,4,8])),
    tuple(uc_closure([0,3,5,6,9,10,12])),
    tuple(uc_closure([1,2,4,8])),
}
while len(uc4_set) < 250:
    k = int(rng.integers(2, 7))
    gens = rng.choice(16, size=k, replace=False).tolist()
    F = tuple(uc_closure(gens))
    if len(F) >= 2: uc4_set.add(F)

max_m4 = -9.0; w4 = None; viol4 = 0
for F in uc4_set:
    mn, wF = test_monotone_adversarial(list(F), 4, trials=60)
    if mn > max_m4: max_m4 = mn; w4 = (F, np.round(wF, 4), mn)
    if mn > 1e-9: viol4 += 1
print(f"  250 diverse 4-bit UC families (x60 adversarial monotone weights): viol={viol4}, max(min_pi D_pi)={max_m4:+.8f}", flush=True)
if w4: print(f"    worst 4-bit: F={w4[0]}, w={w4[1]}, min_D={w4[2]:+.8f}", flush=True)

# ==============================================================================
# PART 2: CHECK GREEDY-D PERMUTATION (AT EACH STEP, PICK BIT MINIMIZING E[D(X_i)])
# ON ALL 3-BIT & 250 4-BIT UC FAMILIES (UNIFORM) + F_1 + MONOTONE WEIGHTS!
# ==============================================================================
print("\n=== PART 2: GREEDY-D PERMUTATION PERFORMANCE ===", flush=True)
def eval_greedy_D(probs, n):
    N = 1 << n
    rem = list(range(n))
    groups = [list(range(N))]
    total_D = 0.0
    pi = []
    for _ in range(n):
        best_bit = None; best_val = 99.0; best_ng = None
        for bit in rem:
            val = 0.0; ng = []
            for idxs in groups:
                g0 = [x for x in idxs if not ((x >> bit) & 1)]
                g1 = [x for x in idxs if ((x >> bit) & 1)]
                p0 = sum(probs[x] for x in g0)
                p1 = sum(probs[x] for x in g1)
                pt = p0 + p1
                if p0 > 1e-15 and p1 > 1e-15:
                    val += pt * D_s(p1 / pt)
                if p0 > 1e-15: ng.append(g0)
                if p1 > 1e-15: ng.append(g1)
            if val < best_val:
                best_val = val; best_bit = bit; best_ng = ng
        total_D += best_val
        pi.append(best_bit)
        rem.remove(best_bit)
        groups = best_ng
    return total_D, pi

g3_max = -9.0; g3_viol = 0
for F in uc3:
    pr = np.zeros(8)
    for x in F: pr[x] = 1.0 / len(F)
    val, _ = eval_greedy_D(pr, 3)
    H = math.log2(len(F))
    if val / H > g3_max: g3_max = val / H
    if val > 1e-12: g3_viol += 1

g4_max = -9.0; g4_viol = 0; g4_w = None
for F in uc4_set:
    pr = np.zeros(16)
    for x in F: pr[x] = 1.0 / len(F)
    val, pi = eval_greedy_D(pr, 4)
    H = math.log2(len(F))
    if val / H > g4_max: g4_max = val / H; g4_w = (F, val/H, pi)
    if val > 1e-12: g4_viol += 1

print(f"  3-bit UC (113): greedy-D viol={g3_viol}, max(D_greedy/H)={g3_max:+.8f}")
print(f"  4-bit UC (250): greedy-D viol={g4_viol}, max(D_greedy/H)={g4_max:+.8f} at {g4_w}")
