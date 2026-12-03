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
    present = np.zeros(256, dtype=np.uint8)
    m = 0
    present[0] = 1
    out_buf[m] = 0
    m += 1
    for i in range(n_gens):
        g = gens[i]
        if present[g] == 0:
            cur_m = m
            for j in range(cur_m):
                u = out_buf[j] | g
                if present[u] == 0:
                    present[u] = 1
                    out_buf[m] = u
                    m += 1
    return m

@njit
def compute_w_p(fam, m, n, order, w_out, p_out):
    for i in range(n):
        p_out[i] = 0.0
        w_out[i] = 0.0
    for idx in range(m):
        x = fam[idx]
        for i in range(n):
            if (x >> i) & 1:
                p_out[i] += 1.0
    for i in range(n):
        p_out[i] /= m

    grp_tot = np.zeros(256, dtype=np.int32)
    grp_one = np.zeros(256, dtype=np.int32)
    touched = np.zeros(256, dtype=np.int32)
    pref = 0
    for step in range(n):
        c = order[step]
        bit = 1 << c
        nt = 0
        for idx in range(m):
            x = fam[idx]
            y = x & pref
            if grp_tot[y] == 0:
                touched[nt] = y
                nt += 1
            grp_tot[y] += 1
            if x & bit:
                grp_one[y] += 1
        wi = 0.0
        for t in range(nt):
            y = touched[t]
            tot = grp_tot[y]
            ones = grp_one[y]
            grp_tot[y] = 0
            grp_one[y] = 0
            if 0 < ones < tot:
                wi += (tot / float(m)) * h_bin(ones / float(tot))
        w_out[c] = wi
        pref |= bit

@njit
def eval_uc2_pair(f1, m1, f2, m2, n):
    # Compute |f1 v f2|
    uv_present = np.zeros(256, dtype=np.uint8)
    uv_sz = 0
    for i in range(m1):
        a = f1[i]
        for j in range(m2):
            u = a | f2[j]
            if uv_present[u] == 0:
                uv_present[u] = 1
                uv_sz += 1
    rhs = math.log2(float(m1)) + math.log2(float(m2)) - math.log2(float(uv_sz))

    # Marginals
    p1 = np.zeros(n, dtype=np.float64)
    p2 = np.zeros(n, dtype=np.float64)
    for idx in range(m1):
        for i in range(n):
            if (f1[idx] >> i) & 1: p1[i] += 1.0
    for idx in range(m2):
        for i in range(n):
            if (f2[idx] >> i) & 1: p2[i] += 1.0
    for i in range(n):
        p1[i] /= m1
        p2[i] /= m2

    # Try 4 orders: desc(p1+p2), desc(p1), desc(p2), desc(max(p1,p2))
    w1 = np.zeros(n, dtype=np.float64)
    w2 = np.zeros(n, dtype=np.float64)
    p1_tmp = np.zeros(n, dtype=np.float64)
    p2_tmp = np.zeros(n, dtype=np.float64)
    keys = np.zeros(n, dtype=np.float64)
    order = np.zeros(n, dtype=np.int32)

    best_L = -1e9
    L_sum_p = 0.0
    for mode in range(4):
        for i in range(n):
            order[i] = i
            if mode == 0: keys[i] = p1[i] + p2[i]
            elif mode == 1: keys[i] = p1[i]
            elif mode == 2: keys[i] = p2[i]
            else: keys[i] = p1[i] if p1[i] > p2[i] else p2[i]
        for i in range(n):
            best = i
            for j in range(i+1, n):
                if keys[order[j]] > keys[order[best]]:
                    best = j
            tmp = order[i]; order[i] = order[best]; order[best] = tmp
        compute_w_p(f1, m1, n, order, w1, p1_tmp)
        compute_w_p(f2, m2, n, order, w2, p2_tmp)
        L = 0.0
        for i in range(n):
            L += w1[i] * p2[i] + w2[i] * p1[i]
        if mode == 0:
            L_sum_p = L
        if L > best_L:
            best_L = L
    return best_L - rhs, L_sum_p - rhs

@njit
def sa_uc2(n, n_restarts, n_steps, seed):
    np.random.seed(seed)
    full_mask = (1 << n) - 1
    best_diff = 1e9
    best_sum_diff = 1e9
    best_g1 = np.zeros(16, dtype=np.int32)
    best_g2 = np.zeros(16, dtype=np.int32)
    best_ng1 = 0; best_ng2 = 0
    f1 = np.zeros(256, dtype=np.int32)
    f2 = np.zeros(256, dtype=np.int32)
    c1 = np.zeros(256, dtype=np.int32)
    c2 = np.zeros(256, dtype=np.int32)

    for r in range(n_restarts):
        ng1 = np.random.randint(2, n + 4)
        ng2 = np.random.randint(2, n + 4)
        g1 = np.zeros(16, dtype=np.int32)
        g2 = np.zeros(16, dtype=np.int32)
        for i in range(ng1): g1[i] = np.random.randint(1, full_mask + 1)
        for i in range(ng2): g2[i] = np.random.randint(1, full_mask + 1)
        m1 = close_union(g1, ng1, f1)
        m2 = close_union(g2, ng2, f2)
        cur_best, cur_sum = eval_uc2_pair(f1, m1, f2, m2, n)
        cur = cur_best

        for step in range(n_steps):
            T = 0.1 * ((0.001 / 0.1) ** (step / float(n_steps)))
            ng1_n = ng1; ng2_n = ng2
            g1_n = g1.copy(); g2_n = g2.copy()
            which = np.random.randint(0, 2)
            op = np.random.randint(0, 3)
            if which == 0:
                if op == 0 and ng1_n < 14:
                    g1_n[ng1_n] = np.random.randint(1, full_mask + 1); ng1_n += 1
                elif op == 1 and ng1_n > 1:
                    idx = np.random.randint(0, ng1_n); g1_n[idx] = g1_n[ng1_n-1]; ng1_n -= 1
                else:
                    idx = np.random.randint(0, ng1_n); g1_n[idx] ^= (1 << np.random.randint(0, n))
                    if g1_n[idx] == 0: g1_n[idx] = 1
            else:
                if op == 0 and ng2_n < 14:
                    g2_n[ng2_n] = np.random.randint(1, full_mask + 1); ng2_n += 1
                elif op == 1 and ng2_n > 1:
                    idx = np.random.randint(0, ng2_n); g2_n[idx] = g2_n[ng2_n-1]; ng2_n -= 1
                else:
                    idx = np.random.randint(0, ng2_n); g2_n[idx] ^= (1 << np.random.randint(0, n))
                    if g2_n[idx] == 0: g2_n[idx] = 1
            m1_n = close_union(g1_n, ng1_n, c1)
            m2_n = close_union(g2_n, ng2_n, c2)
            d_best, d_sum = eval_uc2_pair(c1, m1_n, c2, m2_n, n)
            if d_sum < best_sum_diff:
                best_sum_diff = d_sum
            if d_best < best_diff:
                best_diff = d_best
                best_ng1 = ng1_n; best_ng2 = ng2_n
                for k in range(ng1_n): best_g1[k] = g1_n[k]
                for k in range(ng2_n): best_g2[k] = g2_n[k]
            if d_best < cur or np.random.random() < math.exp((cur - d_best) / T):
                g1 = g1_n; g2 = g2_n; ng1 = ng1_n; ng2 = ng2_n; cur = d_best
    return best_diff, best_sum_diff, best_g1[:best_ng1], best_g2[:best_ng2]

t0 = time.time()
for n in [4, 5, 6, 7]:
    bd, bsd, g1, g2 = sa_uc2(n, 40, 1500, 500 + n)
    print(f"n={n}: min(best4 - rhs) = {bd:+.8f}, min(desc(p1+p2) - rhs) = {bsd:+.8f}")
    if bd < -1e-6:
        print(f"  COUNTEREXAMPLE! g1={list(g1)}, g2={list(g2)}")
print(f"Done in {time.time()-t0:.2f}s")
