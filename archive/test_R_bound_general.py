import math, random, numpy as np

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def uc_closure(gens):
    fam = set(gens)
    fam.add(0)
    changed = True
    while changed:
        changed = False
        new_elems = set()
        for a in fam:
            for b in fam:
                u = a | b
                if u not in fam:
                    new_elems.add(u)
        if new_elems:
            fam |= new_elems
            changed = True
    return sorted(fam)

def compute_wp_weighted(fam, weights, order):
    H = 0.0
    for wt in weights:
        if wt > 1e-300:
            H -= wt * math.log2(wt)
    p = {}
    w = {}
    pref = 0
    for idx in order:
        bit = 1 << idx
        pi = 0.0
        grp_tot = {}
        grp_one = {}
        for x, wt in zip(fam, weights):
            if wt <= 1e-300:
                continue
            k = x & pref
            grp_tot[k] = grp_tot.get(k, 0.0) + wt
            if x & bit:
                pi += wt
                grp_one[k] = grp_one.get(k, 0.0) + wt
        p[idx] = pi
        wi = 0.0
        for k, tot in grp_tot.items():
            o = grp_one.get(k, 0.0)
            if 1e-15 * tot < o < (1.0 - 1e-15) * tot:
                wi += tot * h_bin(o / tot)
        w[idx] = wi
        pref |= bit
    return w, p, H

def all_filters(fam):
    m = len(fam)
    upset = [0] * m
    for i in range(m):
        u = 0
        for j in range(m):
            if (fam[i] & fam[j]) == fam[i]:
                u |= (1 << j)
        upset[i] = u
    filters = set(upset)
    flist = list(filters)
    idx = 0
    while idx < len(flist):
        cur = flist[idx]
        idx += 1
        for i in range(m):
            nxt = cur | upset[i]
            if nxt not in filters:
                filters.add(nxt)
                flist.append(nxt)
    return flist

print("=== Testing R_bound(q_min) for ARBITRARY increasing f: U(Q) -> [1, inf) and ALL filters G0 ===")
random.seed(1)

for name, n, reach in [
    ("Cube 2^2", 2, [0b01, 0b10]),
    ("Cube 2^3", 3, [0b001, 0b010, 0b100]),
    ("Chain 3", 3, [0b111, 0b110, 0b100]),
    ("Chain 4", 4, [0b1111, 0b1110, 0b1100, 0b1000]),
    ("Chain 5", 5, [0b11111, 0b11110, 0b11100, 0b11000, 0b10000]),
    ("V-poset", 3, [0b111, 0b010, 0b100]),
    ("Lambda-poset", 3, [0b101, 0b110, 0b100]),
    ("Diamond", 4, [0b1111, 0b1010, 0b1100, 0b1000]),
]:
    fam = uc_closure(reach)
    M = len(fam)
    rle = list(range(n-1, -1, -1))
    HX0 = math.log2(M)
    filters = all_filters(fam)
    min_R = 1e9
    worst_info = None

    Y0_cache = []
    for fmask in filters:
        idx_list = [i for i in range(M) if (fmask >> i) & 1]
        G0 = [fam[i] for i in idx_list]
        wY0, pY0, HY0 = compute_wp_weighted(G0, [1.0/len(G0)]*len(G0), rle)
        Y0_cache.append((idx_list, wY0, pY0, HY0))

    for trial in range(400):
        scale = random.choice([0.5, 2.0, 5.0, 10.0])
        if trial < 80:
            fmask = random.choice(filters)
            val = 10.0 ** random.uniform(0.0, 8.0)
            f = np.array([1.0 + (val if (fmask >> i) & 1 else 0.0) for i in range(M)])
        else:
            vals = 1.0 + np.exp(np.clip(np.random.randn(M) * scale, -20, 20))
            f = vals.copy()
            for i in range(M):
                for j in range(M):
                    if (fam[j] & fam[i]) == fam[j]:
                        if f[j] > f[i]:
                            f[i] = f[j]
        sum_f = float(np.sum(f))
        p = sum_f / (M + sum_f)
        log2_1mp = math.log2(M) - math.log2(M + sum_f)
        wX1Q, pX1Q, _ = compute_wp_weighted(fam, f / sum_f, rle)

        for idx_list, wY0, pY0, HY0 in Y0_cache:
            k0 = len(idx_list)
            sum_f_G0 = sum(f[i] for i in idx_list)
            q_min = sum_f_G0 / (k0 + sum_f_G0)
            one_m_q = k0 / (k0 + sum_f_G0)
            # accurate h(q_min)
            hq = -q_min * math.log2(q_min) - one_m_q * math.log2(one_m_q) if one_m_q > 1e-300 else 0.0
            L_val = sum(wX1Q[i]*pY0[i] + wY0[i]*pX1Q[i] for i in rle)
            R_val = p * hq + one_m_q * log2_1mp + p * one_m_q * (L_val - HX0)
            if R_val < min_R:
                min_R = R_val
                worst_info = (k0, round(p,6), round(q_min,6), round(L_val,6), round(HX0,6), R_val)

    print(f"  {name:15s}: min R_bound(q_min) = {min_R:+.10f} | worst={worst_info}")
