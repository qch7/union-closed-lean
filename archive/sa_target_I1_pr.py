import numpy as np
from numba import njit
import math, time

@njit
def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

@njit
def close_union(gens, n_gens, out_buf):
    # gens: int32 array
    # BFS closure using presence array (n <= 10 -> 1024)
    present = np.zeros(1024, dtype=np.uint8)
    m = 0
    present[0] = 1
    out_buf[m] = 0
    m += 1
    for i in range(n_gens):
        g = gens[i]
        if present[g] == 0:
            # add g and its unions with existing
            cur_m = m
            for j in range(cur_m):
                u = out_buf[j] | g
                if present[u] == 0:
                    present[u] = 1
                    out_buf[m] = u
                    m += 1
    return m

@njit
def eval_metrics_fast(fam, m, n):
    if m <= 1:
        return 1.0, 1.0, 1.0
    H_tot = math.log2(float(m))
    p = np.zeros(n, dtype=np.float64)
    for idx in range(m):
        x = fam[idx]
        for i in range(n):
            if (x >> i) & 1:
                p[i] += 1.0
    for i in range(n):
        p[i] /= m

    # sort descending
    order = np.arange(n, dtype=np.int32)
    for i in range(n):
        best = i
        for j in range(i+1, n):
            if p[order[j]] > p[order[best]]:
                best = j
        tmp = order[i]; order[i] = order[best]; order[best] = tmp

    # Compute H1 and min_pr
    H1_num = 0.0
    min_pr = 10.0
    pref = 0
    counts = np.zeros(1024, dtype=np.int32)
    touched = np.zeros(1024, dtype=np.int32)

    k = 0
    while k < n:
        val = p[order[k]]
        if val <= 0.0:
            break
        while k < n and abs(p[order[k]] - val) < 1e-12:
            pref |= (1 << order[k])
            k += 1
        next_val = p[order[k]] if k < n else 0.0
        dt = val - next_val
        nt = 0
        for idx in range(m):
            y = fam[idx] & pref
            if counts[y] == 0:
                touched[nt] = y
                nt += 1
            counts[y] += 1
        H_S = 0.0
        for t in range(nt):
            c = counts[touched[t]]
            counts[touched[t]] = 0
            q = c / float(m)
            H_S -= q * math.log2(q)
        H1_num += dt * H_S
        sum_p = 0.0
        for i in range(n):
            if (pref >> i) & 1:
                sum_p += p[i]
        if H_S > 1e-12:
            r = sum_p / H_S
            if r < min_pr:
                min_pr = r

    # Compute I1 (both tie directions)
    I1_min = 10.0
    grp_tot = np.zeros(1024, dtype=np.int32)
    grp_one = np.zeros(1024, dtype=np.int32)
    for rev in range(2):
        ord2 = order.copy()
        if rev == 1:
            i = 0
            while i < n:
                j = i
                while j < n and abs(p[ord2[j]] - p[ord2[i]]) < 1e-12:
                    j += 1
                # reverse i..j-1
                l = i; r = j - 1
                while l < r:
                    tmp = ord2[l]; ord2[l] = ord2[r]; ord2[r] = tmp
                    l += 1; r -= 1
                i = j
        val_I1 = 0.0
        pref2 = 0
        for step in range(n):
            bit = 1 << ord2[step]
            nt = 0
            for idx in range(m):
                x = fam[idx]
                y = x & pref2
                if grp_tot[y] == 0:
                    touched[nt] = y
                    nt += 1
                grp_tot[y] += 1
                if x & bit:
                    grp_one[y] += 1
            for t in range(nt):
                y = touched[t]
                tot = grp_tot[y]
                ones = grp_one[y]
                grp_tot[y] = 0
                grp_one[y] = 0
                if 0 < ones < tot:
                    q = ones / float(tot)
                    val_I1 += (tot / float(m)) * h_bin(q) * q
            pref2 |= bit
        I1_ratio = val_I1 / H_tot
        if I1_ratio < I1_min:
            I1_min = I1_ratio

    return H1_num / H_tot, I1_min, min_pr

@njit
def run_sa(n, target_mode, n_restarts, n_steps, seed):
    # target_mode: 0 = I1, 1 = min_pr, 2 = H1 (non-cube penalty)
    np.random.seed(seed)
    best_val = 10.0
    best_m = 0
    best_gens = np.zeros(32, dtype=np.int32)
    best_ng = 0
    fam_buf = np.zeros(1024, dtype=np.int32)
    cand_buf = np.zeros(1024, dtype=np.int32)
    full_mask = (1 << n) - 1

    for restart in range(n_restarts):
        ng = np.random.randint(3, min(18, 2*n + 4))
        gens = np.zeros(32, dtype=np.int32)
        for i in range(ng):
            gens[i] = np.random.randint(1, full_mask + 1)
        m = close_union(gens, ng, fam_buf)
        h1, i1, pr = eval_metrics_fast(fam_buf, m, n)
        cur = i1 if target_mode == 0 else (pr if target_mode == 1 else h1)
        # avoid exact powers of 2 with all p=0.5 (Boolean cubes) by penalizing if cur == 0.5 exactly
        cur_pen = cur + (1.0 if abs(cur - 0.5) < 1e-9 else 0.0)

        for step in range(n_steps):
            T = 0.05 * ((0.0005 / 0.05) ** (step / float(n_steps)))
            new_gens = gens.copy()
            new_ng = ng
            op = np.random.randint(0, 4)
            if op == 0 and new_ng < 24:
                new_gens[new_ng] = np.random.randint(1, full_mask + 1)
                new_ng += 1
            elif op == 1 and new_ng > 2:
                idx = np.random.randint(0, new_ng)
                new_gens[idx] = new_gens[new_ng - 1]
                new_ng -= 1
            elif op == 2:
                idx = np.random.randint(0, new_ng)
                bit = np.random.randint(0, n)
                new_gens[idx] ^= (1 << bit)
                if new_gens[idx] == 0:
                    new_gens[idx] = 1 << bit
            else:
                idx = np.random.randint(0, new_ng)
                new_gens[idx] = np.random.randint(1, full_mask + 1)

            m2 = close_union(new_gens, new_ng, cand_buf)
            if m2 <= 2:
                continue
            h1_2, i1_2, pr_2 = eval_metrics_fast(cand_buf, m2, n)
            val2 = i1_2 if target_mode == 0 else (pr_2 if target_mode == 1 else h1_2)
            # Check strict violation!
            if val2 < 0.5 - 1e-9:
                if val2 < best_val:
                    best_val = val2
                    best_m = m2
                    best_ng = new_ng
                    for k in range(new_ng):
                        best_gens[k] = new_gens[k]
            pen2 = val2 + (0.2 if abs(val2 - 0.5) < 1e-9 else 0.0)
            if val2 < 0.5 - 1e-9:
                pen2 = val2
            if pen2 < cur_pen or np.random.random() < math.exp((cur_pen - pen2) / T):
                gens = new_gens
                ng = new_ng
                cur = val2
                cur_pen = pen2
                if val2 < best_val and abs(val2 - 0.5) > 1e-9:
                    best_val = val2
                    best_m = m2
                    best_ng = ng
                    for k in range(ng):
                        best_gens[k] = gens[k]
    return best_val, best_m, best_gens[:best_ng]

t0 = time.time()
for mode_idx, name in [(0, "I1"), (1, "min_proj_reimer"), (2, "H1")]:
    print(f"=== SA targeting {name} ===")
    for n in [6, 7, 8, 9]:
        best_val, best_m, best_gens = run_sa(n, mode_idx, 40, 2000, 100 + n*10 + mode_idx)
        print(f"  n={n}: best non-cube {name} = {best_val:.8f} (m={best_m}, gens={list(best_gens[:8])})")
print(f"Done in {time.time()-t0:.2f}s")
