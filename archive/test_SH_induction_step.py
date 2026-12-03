import math, numpy as np

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def split_stats(elems, n):
    """Return q1, S(mu), H(mu), S(mu0), H(mu0), S(mu1), H(mu1), cross_term, c_step."""
    M = len(elems)
    arr = np.array(elems, dtype=np.int64)
    bits = np.stack([((arr >> (n - 1 - k)) & 1) for k in range(n)], axis=1)
    def calc_SH(sub_arr, sub_bits, m_bits):
        Ms = len(sub_arr)
        if Ms <= 1: return 0.0, 0.0, sub_bits.mean(axis=0) if Ms == 1 else np.zeros(m_bits), np.zeros(m_bits)
        p = sub_bits.mean(axis=0)
        Hs = np.zeros(m_bits)
        for k in range(m_bits):
            if k == 0:
                Hs[k] = h_s(float(p[0]))
            else:
                pref = sub_arr >> (m_bits - k)
                order = np.argsort(pref)
                pref_s = pref[order]; b_s = sub_bits[order, k]
                changes = np.concatenate([[0], np.where(pref_s[1:] != pref_s[:-1])[0] + 1, [Ms]])
                Hk = 0.0
                for a, b in zip(changes[:-1], changes[1:]):
                    cnt = b - a
                    if cnt <= 1: continue
                    ones = int(b_s[a:b].sum())
                    if 0 < ones < cnt: Hk += (cnt / Ms) * h_s(ones / cnt)
                Hs[k] = Hk
        return float(p @ Hs), float(Hs.sum()), p, Hs

    S_all, H_all, p_all, Hvec_all = calc_SH(arr, bits, n)
    m0 = bits[:, 0] == 0
    m1 = bits[:, 0] == 1
    if not m0.any() or not m1.any():
        return None
    q1 = float(m1.mean())
    arr0 = arr[m0] & ((1 << (n - 1)) - 1); bits0 = bits[m0, 1:]
    arr1 = arr[m1] & ((1 << (n - 1)) - 1); bits1 = bits[m1, 1:]
    S0, H0, p0, Hv0 = calc_SH(arr0, bits0, n - 1)
    S1, H1, p1, Hv1 = calc_SH(arr1, bits1, n - 1)
    cross = float(np.sum((p1 - p0) * (Hv0 - Hv1)))
    # 1-step induction: (q1 - c)*h(q1) + q1*(1-q1)*cross >= 0  <==>  c <= q1 + q1*(1-q1)*cross / h(q1)
    c_step = q1 + q1 * (1 - q1) * cross / h_s(q1)
    # Also check: (S_all - c*H_all) - (1-q1)*(S0 - c*H0) - q1*(S1 - c*H1) == (q1-c)*h(q1) + q1*(1-q1)*cross!
    return q1, S_all / H_all, c_step, cross, H0 - H1, p_all

# Test on 4-bit and 5-bit UC families (AND check all permutations of first bit!)
rng = np.random.default_rng(7)
for n in [4, 5, 6]:
    N = 1 << n
    uc_set = set()
    for _ in range(10000):
        k = rng.integers(1, 7)
        gens = rng.choice(N, size=k, replace=False)
        mask = 1 if rng.random() < 0.7 else 0
        for g in gens:
            cur = [u for u in range(N) if (mask >> u) & 1]
            mask |= (1 << g)
            for c in cur: mask |= (1 << (c | g))
        if bin(mask).count('1') >= 2 and bin(mask).count('1') <= 64:
            uc_set.add(mask)
    min_ratio = 9.0; worst_r = None
    min_cstep = 9.0; worst_c = None
    for mask in list(uc_set)[:2000]:
        elems = [u for u in range(N) if (mask >> u) & 1]
        res = split_stats(elems, n)
        if res is None: continue
        q1, ratio, c_step, cross, dH, p = res
        if ratio < min_ratio: min_ratio = ratio; worst_r = (elems, q1, ratio, p)
        if c_step < min_cstep: min_cstep = c_step; worst_c = (elems, q1, ratio, c_step, cross, dH, p)
    print(f"n={n}: MIN global S/H = {min_ratio:.6f} | MIN 1-step c_step = {min_cstep:.6f}")
    elems, q1, ratio, c_step, cross, dH, p = worst_c
    print(f"  worst c_step: |F|={len(elems)}, q1={q1:.4f}, S/H={ratio:.4f}, cross={cross:.4f}, H0-H1={dH:.4f}, p={np.round(p,3)}")
