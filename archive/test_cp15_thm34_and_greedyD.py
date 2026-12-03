import math, itertools, numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D_fn(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def is_uc(F):
    S = set(F)
    for a in F:
        for b in F:
            if (a | b) not in S:
                return False
    return True

def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst:
                new.add(a | b)
        if len(new) == len(S):
            return sorted(S)
        S = new

def compute_D_and_Phi33(F, n, perm, weights=None):
    # Reorder bits by perm: new bit k is old bit perm[k]
    if weights is None:
        w = np.ones(len(F), dtype=np.float64) / len(F)
    else:
        w = np.array(weights, dtype=np.float64)
        w = w / w.sum()
    # Map elements to reordered bitmasks (bit 0 = perm[0], ..., bit n-1 = perm[n-1])
    remapped = []
    for x in F:
        y = 0
        for k, b in enumerate(perm):
            if (x >> b) & 1:
                y |= (1 << k)
        remapped.append(y)
    # Build probability array P[0..2^n-1]
    P = np.zeros(1 << n, dtype=np.float64)
    for y, wi in zip(remapped, w):
        P[y] += wi

    # Compute conditional probabilities X_k(prefix) for k = 0..n-1
    # prefix has k bits (bits 0..k-1)
    cond_p = []
    pref_prob = []
    for k in range(n):
        m = 1 << k
        pp = np.zeros(m, dtype=np.float64)
        p1 = np.zeros(m, dtype=np.float64)
        mask = m - 1
        for y in range(1 << n):
            if P[y] == 0.0: continue
            pr = y & mask
            pp[pr] += P[y]
            if (y >> k) & 1:
                p1[pr] += P[y]
        cp = np.where(pp > 0, p1 / np.maximum(pp, 1e-30), 0.0)
        cond_p.append(cp)
        pref_prob.append(pp)

    # Compute D_k = E[D(X_k)] and Delta_k (Theorem 34)
    D_terms = np.zeros(n, dtype=np.float64)
    down_terms = np.zeros(n, dtype=np.float64)
    for k in range(n):
        m = 1 << k
        for pr in range(m):
            if pref_prob[k][pr] == 0.0: continue
            xk = cond_p[k][pr]
            D_terms[k] += pref_prob[k][pr] * D_fn(xk)
            if xk <= 0.0 or xk >= 1.0 or k == n - 1:
                continue
            # Split at bit k: branch A starts at pr0 = pr, branch B starts at pr1 = pr | (1<<k)
            # Propagate comonotone coupling for i = k+1..n-1!
            # Distribution over pairs of prefixes (a, b) of length i
            dist = {(pr, pr | (1 << k)): 1.0}
            s_down = 0.0
            for i in range(k + 1, n):
                new_dist = {}
                cp_i = cond_p[i]
                for (a, b), prob in dist.items():
                    xa = cp_i[a]; xb = cp_i[b]
                    s_down += prob * (h(max(xa, xb)) - 0.5 * (h(xa) + h(xb)))
                    # Comonotone step:
                    p11 = min(xa, xb)
                    p00 = 1.0 - max(xa, xb)
                    p10 = max(0.0, xa - xb)
                    p01 = max(0.0, xb - xa)
                    bit = 1 << i
                    if p00 > 0: new_dist[(a, b)] = new_dist.get((a, b), 0.0) + prob * p00
                    if p11 > 0: new_dist[(a | bit, b | bit)] = new_dist.get((a | bit, b | bit), 0.0) + prob * p11
                    if p10 > 0: new_dist[(a | bit, b)] = new_dist.get((a | bit, b), 0.0) + prob * p10
                    if p01 > 0: new_dist[(a, b | bit)] = new_dist.get((a, b | bit), 0.0) + prob * p01
                dist = new_dist
            down_terms[k] += 2.0 * pref_prob[k][pr] * xk * (1.0 - xk) * s_down
    return D_terms, down_terms

# ==============================================================================
# TEST 1: ALL 113 3-BIT UC FAMILIES — CHECK SIGN OF D_pi, Phi33, down_sum, AND Delta_k!
# ==============================================================================
print("=== TEST 1: ALL 113 3-BIT UC FAMILIES (n=3) ===", flush=True)
uc3 = []
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) >= 2 and is_uc(F):
        uc3.append(F)
print(f"Found {len(uc3)} 3-bit UC families with |F|>=2")

max_delta_k = -99.0
all_avg_down_nonneg = 0
exists_down_nonneg = 0
min_avg_down = 99.0
min_max_down = 99.0
max_avg_D = -99.0
max_min_D = -99.0
for F in uc3:
    downs = []
    Ds = []
    for perm in itertools.permutations(range(3)):
        Dt, down_t = compute_D_and_Phi33(F, 3, perm)
        Delta = Dt + down_t
        max_delta_k = max(max_delta_k, float(np.max(Delta)))
        Ds.append(float(np.sum(Dt)))
        downs.append(float(np.sum(down_t)))
    avg_down = np.mean(downs)
    max_down = np.max(downs)
    if avg_down >= -1e-12: all_avg_down_nonneg += 1
    if max_down >= -1e-12: exists_down_nonneg += 1
    min_avg_down = min(min_avg_down, avg_down)
    min_max_down = min(min_max_down, max_down)
    max_avg_D = max(max_avg_D, float(np.mean(Ds)))
    max_min_D = max(max_min_D, float(np.min(Ds)))

print(f"  THEOREM 34 CHECK: max_{'{F,pi,k}'} Delta_k(pi) = {max_delta_k:+.10f} (should be <= 0!)")
print(f"  avg_pi D_pi: max = {max_avg_D:+.8f} | min_pi D_pi: max = {max_min_D:+.8f}")
print(f"  down_sum = Phi33 - D_pi:")
print(f"    avg_pi(down_sum) >= 0 on {all_avg_down_nonneg}/{len(uc3)} families (min = {min_avg_down:+.8f})")
print(f"    max_pi(down_sum) >= 0 on {exists_down_nonneg}/{len(uc3)} families (min = {min_max_down:+.8f})")

# ==============================================================================
# TEST 2: STRESS-TEST GREEDY-D AND CONJECTURE M ON 5-BIT & 6-BIT UC FAMILIES!
# ==============================================================================
print("\n=== TEST 2: GREEDY-D & MIN_pi D_pi ON DIVERSE 5-BIT & 6-BIT UC FAMILIES ===", flush=True)

def greedy_D_perm(F, n, weights=None):
    if weights is None:
        w = np.ones(len(F), dtype=np.float64) / len(F)
    else:
        w = np.array(weights, dtype=np.float64); w /= w.sum()
    rem = list(range(n))
    perm = []
    # Keep groups of element indices by current prefix
    groups = [list(range(len(F)))]
    total_D = 0.0
    for step in range(n):
        best_b = None; best_val = 1e9
        for b in rem:
            val = 0.0
            for grp in groups:
                sw = sum(w[idx] for idx in grp)
                if sw <= 0: continue
                sw1 = sum(w[idx] for idx in grp if (F[idx] >> b) & 1)
                val += sw * D_fn(sw1 / sw)
            if val < best_val:
                best_val = val; best_b = b
        perm.append(best_b)
        rem.remove(best_b)
        total_D += best_val
        new_groups = []
        for grp in groups:
            g0 = [idx for idx in grp if not ((F[idx] >> best_b) & 1)]
            g1 = [idx for idx in grp if ((F[idx] >> best_b) & 1)]
            if g0: new_groups.append(g0)
            if g1: new_groups.append(g1)
        groups = new_groups
    return perm, total_D

rng = np.random.default_rng(2026)
for n, n_trials in [(5, 500), (6, 300), (7, 150)]:
    max_greedy = -99.0
    viol_greedy = 0
    viol_F = None
    for t in range(n_trials):
        # Diverse generators: sparse, skewed, chains, blocks, low-weight!
        mode = t % 5
        if mode == 0:
            k_gen = rng.integers(2, n + 2)
            gens = [int(rng.integers(0, 1 << n)) for _ in range(k_gen)]
        elif mode == 1:
            # Low weight generators (likely to have small p_i!)
            k_gen = rng.integers(2, n + 3)
            gens = [0]
            for _ in range(k_gen):
                x = 0
                for b in range(n):
                    if rng.random() < 0.25: x |= (1 << b)
                gens.append(x)
        elif mode == 2:
            # Skewed probabilities per bit
            probs = rng.uniform(0.05, 0.5, size=n)
            k_gen = rng.integers(3, n + 4)
            gens = [0]
            for _ in range(k_gen):
                x = 0
                for b in range(n):
                    if rng.random() < probs[b]: x |= (1 << b)
                gens.append(x)
        elif mode == 3:
            # Singletons + sparse pairs + 0
            gens = [0] + [1 << b for b in range(rng.integers(1, n))] + [int(rng.integers(0, 1 << n)) for _ in range(2)]
        else:
            # Chain + perturbations
            gens = [0]
            cur = 0
            for b in rng.permutation(n):
                if rng.random() < 0.6:
                    cur |= (1 << int(b))
                    gens.append(cur)
            for _ in range(2):
                gens.append(int(rng.integers(0, 1 << n)))
        F = closure(gens)
        if len(F) < 2: continue
        perm, gD = greedy_D_perm(F, n)
        if gD > max_greedy:
            max_greedy = gD
        if gD > 1e-10:
            viol_greedy += 1
            if viol_F is None: viol_F = (F, perm, gD)
    print(f"  n={n} ({n_trials} diverse UC families): Greedy-D viols = {viol_greedy}/{n_trials} | max Greedy-D = {max_greedy:+.10f}", flush=True)
    if viol_F is not None:
        F, perm, gD = viol_F
        print(f"    First Greedy-D viol: |F|={len(F)}, gD={gD:+.6f}, F={F[:12]}", flush=True)
        # Check if min_pi D_pi <= 0 on this family!
        if n <= 6:
            best_D = 99.0
            for p in itertools.permutations(range(n)):
                Dt, _ = compute_D_and_Phi33(F, n, p) if n <= 5 else (np.array([0.0]), None)
                if n <= 5:
                    s = float(np.sum(Dt))
                    if s < best_D: best_D = s
            if n <= 5:
                print(f"    Exhaustive min_pi D_pi on viol family = {best_D:+.8f}", flush=True)

# Also test classic extreme families: F_K (K=3,4,5,6), Moffat-UC-closure, down-sets!
print("\n=== TEST 3: EXTREME / STRUCTURED UC FAMILIES (F_K, K=3..8) ===", flush=True)
for K in [3, 4, 5, 6, 7]:
    # F_K: ground set of size K + 1 (or K): all subsets of [K] except singletons, wait:
    # Actually standard Frankl F_K = {empty} U {all subsets of [K] of size >= 2}? No, size >= 2 is UC!
    # Wait: even more extreme: F_{n, r} = {0} U {x in {0,1}^n : |x| >= r}!
    for r in [2, 3]:
        if r > K: continue
        F = [0] + [x for x in range(1, 1 << K) if bin(x).count('1') >= r]
        perm, gD = greedy_D_perm(F, K)
        # p_max
        p_max = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(K))
        print(f"  F_{{K={K}, r={r}}} (|F|={len(F):3d}, p={p_max:.4f}): Greedy-D = {gD:+.8f}", flush=True)
