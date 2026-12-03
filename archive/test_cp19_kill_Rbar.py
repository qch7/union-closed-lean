import numpy as np
from itertools import combinations

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def exact_Rbar(arr):
    """Exact Rbar(F) = E_{pi ~ Unif(S_n)}[ sum_k E[(1-X_k) h(X_k)] ] / H(F)
    by iterating over all subsets S of [n] (exact for n <= 12!).
    Wait:
      E_pi[ sum_{k=1}^n E[(1-X_{pi(k)}) h(X_{pi(k)})] ]
      = sum_{S subset [n], |S|=m < n} (m! (n-1-m)! / n!) * sum_{i not in S} E[(1-p_i(A_S)) h(p_i(A_S))]
      = sum_{S != [n]} (1 / (n * C(n-1, |S|))) * sum_{i not in S} E[(1-p_i(A_S)) h(p_i(A_S))]
    """
    M, n = arr.shape
    H_F = np.log2(M)
    if H_F < 1e-12:
        return 0.0, 0.0
    # Convert rows to integer bitmasks
    masks = np.zeros(M, dtype=np.int32)
    for j in range(n):
        masks |= (arr[:, j].astype(np.int32) << j)
    # Precompute binomial weights w_m = 1 / (n * C(n-1, m))
    from math import comb
    w_m = [1.0 / (n * comb(n - 1, m)) for m in range(n)]
    num = 0.0
    den = 0.0
    # Iterate over all S (bitmask 0 .. 2^n - 2)
    for S in range((1 << n) - 1):
        m = S.bit_count()
        wm = w_m[m]
        # Partition M sets by (masks & S)
        keys = masks & S
        # Sort by keys to group fast
        order = np.argsort(keys)
        sorted_keys = keys[order]
        sorted_masks = masks[order]
        # Find group boundaries
        splits = np.flatnonzero(np.diff(sorted_keys)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [M]))
        # Precompute missing bits
        missing = [i for i in range(n) if not ((S >> i) & 1)]
        for st, en in zip(starts, ends):
            cnt = en - st
            if cnt <= 1:
                continue
            grp = sorted_masks[st:en]
            prob_g = cnt / M
            for i in missing:
                c1 = int(np.count_nonzero((grp >> i) & 1))
                if c1 == 0 or c1 == cnt:
                    continue
                x = c1 / cnt
                hx = float(h(x))
                num += wm * prob_g * (1.0 - x) * hx
                den += wm * prob_g * hx
    pmax = float(np.max(np.mean(arr, axis=0)))
    return num / den, pmax

def mc_Rbar(arr, n_perms=200, seed=0):
    rng = np.random.default_rng(seed)
    M, n = arr.shape
    num_tot = 0.0
    den_tot = 0.0
    for _ in range(n_perms):
        perm = rng.permutation(n)
        groups = [np.arange(M)]
        for idx in perm:
            ng = []
            for g in groups:
                if len(g) <= 1:
                    continue
                col = arr[g, idx]
                c1 = int(np.sum(col))
                if 0 < c1 < len(g):
                    x = c1 / len(g)
                    hx = float(h(x))
                    w = len(g) / M
                    num_tot += w * (1.0 - x) * hx
                    den_tot += w * hx
                    ng.append(g[col == 0])
                    ng.append(g[col == 1])
                else:
                    ng.append(g)
            groups = ng
    pmax = float(np.max(np.mean(arr, axis=0)))
    return num_tot / den_tot, pmax

print("=== TESTING Rbar(F) = E_{pi ~ Unif(S_n)}[R(F, pi)] ON REAL UC FAMILIES ===")

# 1. Chain(T)
for T in [3, 5, 8]:
    arr = np.array([[1]*t + [0]*(T-t) for t in range(T+1)], dtype=np.int8)
    rb, pm = exact_Rbar(arr)
    print(f"Chain(T={T:2d})         |F|={len(arr):4d} pmax={pm:.4f} Rbar={rb:.6f}")

# 2. FamA (G_{T, K})
for T, K in [(4, 3), (6, 3), (8, 3), (8, 4), (16, 4), (32, 5)]:
    rows = []
    for b in range(1 << K):
        rows.append([0]*T + [(b >> j) & 1 for j in range(K)])
    for t in range(1, T + 1):
        rows.append([1]*t + [0]*(T - t) + [1]*K)
    arr = np.array(rows, dtype=np.int8)
    rb, pm = exact_Rbar(arr) if T + K <= 11 else mc_Rbar(arr, 300)
    print(f"FamA(T={T:2d}, K={K})     |F|={len(arr):4d} pmax={pm:.4f} Rbar={rb:.6f}")

# 3. UpperLayer(n, k) + emptyset
for n in [6, 8, 10]:
    for k in [2, n//2, n-1]:
        rows = [[0]*n]
        for sz in range(k, n+1):
            for comb in combinations(range(n), sz):
                r = [0]*n
                for c in comb: r[c] = 1
                rows.append(r)
        arr = np.array(rows, dtype=np.int8)
        rb, pm = exact_Rbar(arr)
        print(f"Upper(n={n:2d}, k={k:2d})    |F|={len(arr):4d} pmax={pm:.4f} Rbar={rb:.6f}")

# 4. CoChainStar(m, T)
for m, T in [(2, 3), (2, 5), (3, 3), (4, 3)]:
    n = m * T
    rows = [[0]*n, [1]*n]
    for i in range(m):
        for t in range(1, T+1):
            r = [1]*n
            for u in range(t): r[i*T + u] = 0
            rows.append(r)
    arr = np.array(rows, dtype=np.int8)
    rb, pm = exact_Rbar(arr) if n <= 10 else mc_Rbar(arr, 400)
    print(f"CoChainStar({m},{T})    |F|={len(arr):4d} pmax={pm:.4f} Rbar={rb:.6f}")

# 5. Adversarial SA / Hill-climbing to MAXIMIZE Rbar(F) over REAL UC families (n = 4, 5, 6, 7)!
def uc_closure(gens):
    F = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(F)
        add = set()
        for i in range(len(lst)):
            for j in range(i, len(lst)):
                u = lst[i] | lst[j]
                if u not in F:
                    add.add(u)
        if add:
            F |= add
            changed = True
    return F

print("\n=== ADVERSARIAL SEARCH TO MAXIMIZE Rbar(F) OVER REAL UC FAMILIES (n=4..7) ===")
rng = np.random.default_rng(2026)
for n in [4, 5, 6, 7]:
    best_rb = 0.0
    best_F = None
    best_pm = 0.0
    n_trials = 600 if n <= 5 else (300 if n == 6 else 120)
    for t in range(n_trials):
        m_gen = int(rng.integers(2, min(8, 2*n)))
        gens = {0} | {int(rng.integers(1, 1 << n)) for _ in range(m_gen)}
        F = uc_closure(gens)
        if len(F) < 3:
            continue
        lst = sorted(F)
        arr = np.array([[(x >> j) & 1 for j in range(n)] for x in lst], dtype=np.int8)
        keep = np.sum(arr, axis=0) > 0
        arr = arr[:, keep]
        if arr.shape[1] < 2:
            continue
        rb, pm = exact_Rbar(arr)
        if rb > best_rb:
            best_rb = rb; best_F = lst; best_pm = pm
    # Now hill-climb from best_F (try adding/removing sets while maintaining UC)
    cur_F = set(best_F)
    for step in range(80):
        # Try removing a non-join-irreducible? Or adding 1 set and taking closure, or removing 1 set if still UC
        cand = set(cur_F)
        if rng.random() < 0.5 and len(cand) > 3:
            # remove a random set and check UC
            rem = int(rng.choice(list(cand)))
            cand.remove(rem)
            # check UC
            lst = list(cand)
            ok = True
            for i in range(len(lst)):
                for j in range(i, len(lst)):
                    if (lst[i] | lst[j]) not in cand:
                        ok = False; break
                if not ok: break
            if not ok:
                continue
        else:
            cand.add(int(rng.integers(0, 1 << n)))
            cand = uc_closure(cand)
        lst = sorted(cand)
        arr = np.array([[(x >> j) & 1 for j in range(n)] for x in lst], dtype=np.int8)
        keep = np.sum(arr, axis=0) > 0
        arr = arr[:, keep]
        if arr.shape[1] < 2:
            continue
        rb, pm = exact_Rbar(arr)
        if rb > best_rb + 1e-9:
            best_rb = rb; best_F = lst; best_pm = pm; cur_F = cand
    print(f"n={n}: MAX Rbar = {best_rb:.6f} (|F|={len(best_F)}, pmax={best_pm:.4f}) | F[:8]={best_F[:8]}")
