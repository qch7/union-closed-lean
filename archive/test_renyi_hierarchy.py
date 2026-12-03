import numpy as np
import math
import time
from numba import njit

@njit
def eval_hierarchy_numba(fam_arr, n):
    """
    Returns (sc_Hinf, sc_H2, sc_H1, sc_H0, max_p) for superlevel integrals divided by log2(|F|).
    """
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0, 1.0, 1.0
    H_total = math.log2(float(N))
    counts = np.zeros(n, dtype=np.int64)
    for i in range(N):
        x = fam_arr[i]
        for b in range(n):
            if (x >> b) & 1:
                counts[b] += 1
    order = np.arange(n, dtype=np.int64)
    for i in range(1, n):
        key = order[i]
        kc = counts[key]
        j = i - 1
        while j >= 0 and counts[order[j]] < kc:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    max_p = counts[order[0]] / float(N)
    mask = np.int64(0)
    int_inf = 0.0
    int_2 = 0.0
    int_1 = 0.0
    int_0 = 0.0
    proj = np.empty(N, dtype=np.int64)
    idx = 0
    while idx < n:
        c = counts[order[idx]]
        if c == 0:
            break
        while idx < n and counts[order[idx]] == c:
            mask |= (np.int64(1) << order[idx])
            idx += 1
        next_c = counts[order[idx]] if idx < n else 0
        dt = (c - next_c) / float(N)
        if dt > 0.0:
            for i in range(N):
                proj[i] = fam_arr[i] & mask
            proj.sort()
            H1 = 0.0
            sum_p2 = 0.0
            max_run = 0
            n_distinct = 0
            run = 1
            for i in range(1, N):
                if proj[i] == proj[i - 1]:
                    run += 1
                else:
                    n_distinct += 1
                    if run > max_run:
                        max_run = run
                    p = run / float(N)
                    H1 -= p * math.log2(p)
                    sum_p2 += p * p
                    run = 1
            n_distinct += 1
            if run > max_run:
                max_run = run
            p = run / float(N)
            H1 -= p * math.log2(p)
            sum_p2 += p * p

            H0 = math.log2(float(n_distinct))
            H2 = -math.log2(sum_p2)
            Hinf = -math.log2(max_run / float(N))
            int_0 += dt * H0
            int_1 += dt * H1
            int_2 += dt * H2
            int_inf += dt * Hinf
    return int_inf / H_total, int_2 / H_total, int_1 / H_total, int_0 / H_total, max_p

@njit
def union_closure_bitset(gens, n):
    M = 1 << n
    present = np.zeros(M, dtype=np.uint8)
    fam = np.empty(M, dtype=np.int64)
    sz = 0
    for gi in range(len(gens)):
        g = gens[gi]
        if present[g] == 0:
            old_sz = sz
            present[g] = 1
            fam[sz] = g
            sz += 1
            for i in range(old_sz):
                u = fam[i] | g
                if present[u] == 0:
                    present[u] = 1
                    fam[sz] = u
                    sz += 1
    return fam[:sz]

@njit
def find_jis_numba(fam):
    N = len(fam)
    arr = np.sort(fam)
    jis = np.empty(N, dtype=np.int64)
    jsz = 0
    for i in range(N):
        x = arr[i]
        sub_u = np.int64(0)
        for j in range(i):
            y = arr[j]
            if (y & x) == y:
                sub_u |= y
                if sub_u == x:
                    break
        if sub_u != x:
            jis[jsz] = x
            jsz += 1
    return jis[:jsz]

@njit
def is_cube_numba(fam, n):
    N = len(fam)
    if N == 0 or (N & (N - 1)) != 0:
        return False
    # Check if every active bit has count == N//2 and score == 0.5? Better: check if all active bits have count == N//2
    half = N // 2
    for b in range(n):
        cnt = 0
        for i in range(N):
            if (fam[i] >> b) & 1:
                cnt += 1
        if cnt != 0 and cnt != N and cnt != half:
            return False
    return True

# 1. Exhaustive check on n=4 for ALL four levels H_inf, H_2, H_1, H_0!
def enumerate_all_uc_families(n):
    M = 1 << n
    results = []
    chosen = []
    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                results.append(tuple(chosen))
            return
        dfs(y - 1, cmask)
        ok = True
        for x in chosen:
            u = x | y
            if u != y and not ((cmask >> u) & 1):
                ok = False
                break
        if ok:
            chosen.append(y)
            dfs(y - 1, cmask | (1 << y))
            chosen.pop()
    dfs(M - 1, 0)
    return results

print("=== 1. Exhaustive n=4 check across H_inf, H_2, H_1, H_0 ===")
fams4 = enumerate_all_uc_families(4)
mins = [1.0, 1.0, 1.0, 1.0]
min_fams = [None, None, None, None]
names = ["H_inf", "H_2", "H_1", "H_0"]
for fam in fams4:
    arr = np.array(fam, dtype=np.int64)
    vals = eval_hierarchy_numba(arr, 4)
    for k in range(4):
        if vals[k] < mins[k] - 1e-12:
            mins[k] = vals[k]
            min_fams[k] = (fam, vals)
for k in range(4):
    print(f"  {names[k]:5s}: min = {mins[k]:.8f}, fam = {min_fams[k][0]}, all_vals = {tuple(round(x,6) for x in min_fams[k][1])}")

# 2. Non-cube constrained deep Numba SA for H_1, H_2, H_inf, H_0 on n=5..11!
@njit
def deep_noncube_sa(n, target_idx, min_size, n_restarts, n_steps, seed):
    np.random.seed(seed)
    M = 1 << n
    best_sc = 1.0
    best_all = (1.0, 1.0, 1.0, 1.0, 1.0)
    best_fam = np.empty(1, dtype=np.int64)
    for r in range(n_restarts):
        # Start from diverse medium/large families
        mode = r % 3
        if mode == 0 and n <= 10:
            fam = np.arange(M, dtype=np.int64)
            # Remove 1..min(30, M-min_size) random JIs
            k_rem = np.random.randint(1, max(2, min(40, M - min_size)))
            for _ in range(k_rem):
                jis = find_jis_numba(fam)
                if len(jis) == 0 or len(fam) <= min_size:
                    break
                rem = jis[np.random.randint(0, len(jis))]
                if rem == 0 and len(jis) > 1:
                    continue
                nf = np.empty(len(fam) - 1, dtype=np.int64)
                p = 0
                for i in range(len(fam)):
                    if fam[i] != rem:
                        nf[p] = fam[i]
                        p += 1
                fam = nf
        elif mode == 1:
            ng = np.random.randint(4, min(25, 3 * n))
            gens = np.empty(ng + 1, dtype=np.int64)
            gens[0] = 0
            for gi in range(ng):
                gens[gi + 1] = np.random.randint(1, M)
            fam = union_closure_bitset(gens, n)
        else:
            # High min-size generators (>= 3 bits)
            ng = np.random.randint(5, min(25, 3 * n))
            gens = np.empty(ng + 1, dtype=np.int64)
            gens[0] = 0
            for gi in range(ng):
                while True:
                    x = np.random.randint(1, M)
                    cnt = 0
                    tmp = x
                    while tmp > 0:
                        cnt += tmp & 1
                        tmp >>= 1
                    if cnt >= 3:
                        gens[gi + 1] = x
                        break
            fam = union_closure_bitset(gens, n)

        if len(fam) < min_size:
            continue
        vals = eval_hierarchy_numba(fam, n)
        cur_sc = vals[target_idx]
        cur_pen = 0.05 if is_cube_numba(fam, n) else 0.0
        cur_obj = cur_sc + cur_pen
        if not is_cube_numba(fam, n) and cur_sc < best_sc:
            best_sc = cur_sc
            best_all = vals
            best_fam = fam.copy()

        T = 0.012
        for step in range(n_steps):
            do_rem = (np.random.random() < 0.65) and (len(fam) > min_size)
            if do_rem:
                jis = find_jis_numba(fam)
                if len(jis) == 0:
                    continue
                rem = jis[np.random.randint(0, len(jis))]
                nf = np.empty(len(fam) - 1, dtype=np.int64)
                p = 0
                for i in range(len(fam)):
                    if fam[i] != rem:
                        nf[p] = fam[i]
                        p += 1
            else:
                x = np.random.randint(0, M)
                gens = np.empty(len(fam) + 1, dtype=np.int64)
                for i in range(len(fam)):
                    gens[i] = fam[i]
                gens[len(fam)] = x
                nf = union_closure_bitset(gens, n)
                if len(nf) == len(fam) or len(nf) < min_size:
                    continue
            nvals = eval_hierarchy_numba(nf, n)
            nsc = nvals[target_idx]
            ncube = is_cube_numba(nf, n)
            if not ncube and nsc < best_sc:
                best_sc = nsc
                best_all = nvals
                best_fam = nf.copy()
                if target_idx >= 2 and best_sc < 0.5 - 1e-10:
                    return best_sc, best_all, best_fam
            nobj = nsc + (0.05 if ncube else 0.0)
            diff = nobj - cur_obj
            if diff <= 0.0 or np.random.random() < math.exp(-diff / max(T, 1e-6)):
                fam = nf
                cur_obj = nobj
            T *= 0.985
    return best_sc, best_all, best_fam

print("\n=== 2. Deep Non-Cube SA for H_inf (idx=0), H_2 (idx=1), H_1 (idx=2) on n=5..10 ===")
for tidx, tname in [(0, "H_inf"), (1, "H_2"), (2, "H_1")]:
    print(f"\n--- Optimizing {tname} ---")
    for n, msz, restarts, steps in [(5, 8, 300, 120), (6, 12, 300, 120), (7, 16, 200, 100), (8, 20, 100, 80), (9, 25, 50, 60)]:
        bsc, ball, bfam = deep_noncube_sa(n, tidx, msz, restarts, steps, 42 + 100*tidx + n)
        print(f"  n={n} (|F|>={msz}): min_{tname}={bsc:.8f} | (Hinf={ball[0]:.5f}, H2={ball[1]:.5f}, H1={ball[2]:.5f}, H0={ball[3]:.5f}, mp={ball[4]:.5f}) |F|={len(bfam)}")
        if bsc < 0.5 - 1e-9:
            print(f"    -> BREAKS 0.5! sample={bfam[:16]}")
