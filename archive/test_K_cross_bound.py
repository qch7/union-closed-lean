import math, numpy as np

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def calc_SH(sub_arr, sub_bits, m_bits):
    Ms = len(sub_arr)
    if Ms <= 1: return 0.0, 0.0, (sub_bits.mean(axis=0) if Ms == 1 else np.zeros(m_bits)), np.zeros(m_bits)
    p = sub_bits.mean(axis=0)
    Hs = np.zeros(m_bits)
    for k in range(m_bits):
        if k == 0: Hs[k] = h_s(float(p[0]))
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

# Check BOTH:
#   1) min K(mu0, mu1) / (H0 + H1) over all UC families (n=4, 5, 6)!
#   2) min c_ind where (q1 - c)*h(q1) + q1*(1-q1)*(K - c*(H0+H1)) >= 0!
#      Solve: c_ind = (q1*h(q1) + q1*(1-q1)*K) / (h(q1) + q1*(1-q1)*(H0 + H1))!!
rng = np.random.default_rng(7)
for n in [4, 5, 6]:
    N = 1 << n
    uc_set = set()
    for _ in range(12000):
        k = rng.integers(1, 7)
        gens = rng.choice(N, size=k, replace=False)
        mask = 1 if rng.random() < 0.7 else 0
        for g in gens:
            cur = [u for u in range(N) if (mask >> u) & 1]
            mask |= (1 << g)
            for c in cur: mask |= (1 << (c | g))
        if 2 <= bin(mask).count('1') <= 64: uc_set.add(mask)

    min_KH = 9.0; worst_KH = None
    min_cind = 9.0; worst_cind = None
    for mask in list(uc_set)[:2000]:
        elems = [u for u in range(N) if (mask >> u) & 1]
        arr = np.array(elems, dtype=np.int64)
        bits = np.stack([((arr >> (n - 1 - k)) & 1) for k in range(n)], axis=1)
        m0 = bits[:, 0] == 0; m1 = bits[:, 0] == 1
        if not m0.any() or not m1.any(): continue
        q1 = float(m1.mean())
        S0, H0, p0, Hv0 = calc_SH(arr[m0] & ((1<<(n-1))-1), bits[m0, 1:], n - 1)
        S1, H1, p1, Hv1 = calc_SH(arr[m1] & ((1<<(n-1))-1), bits[m1, 1:], n - 1)
        K = float(np.sum(p1 * Hv0 + p0 * Hv1))
        if H0 + H1 > 1e-9:
            rKH = K / (H0 + H1)
            if rKH < min_KH: min_KH = rKH; worst_KH = (len(elems), q1, H0, H1, K, bits.mean(axis=0))
        cind = (q1 * h_s(q1) + q1 * (1 - q1) * K) / (h_s(q1) + q1 * (1 - q1) * (H0 + H1))
        if cind < min_cind: min_cind = cind; worst_cind = (len(elems), q1, H0, H1, K, bits.mean(axis=0))
    print(f"n={n}: MIN K/(H0+H1) = {min_KH:.6f} | MIN c_ind = {min_cind:.6f}")
    print(f"  worst K/(H0+H1): |F|={worst_KH[0]}, q1={worst_KH[1]:.4f}, H0={worst_KH[2]:.3f}, H1={worst_KH[3]:.3f}, K={worst_KH[4]:.3f}, p={np.round(worst_KH[5],3)}")
    print(f"  worst c_ind:     |F|={worst_cind[0]}, q1={worst_cind[1]:.4f}, H0={worst_cind[2]:.3f}, H1={worst_cind[3]:.3f}, K={worst_cind[4]:.3f}, p={np.round(worst_cind[5],3)}")

# ALSO check c_ind on the EXACT 1-step induction for a chain of length n+1 (n = 2..40):
# On chain: q1 = 1/(n+1), H1 = 0, H0 = log2(n), K = H0 = log2(n) => c_ind = (q1*h(q1) + q1*(1-q1)*log2(n)) / (h(q1) + q1*(1-q1)*log2(n))!
print("\n=== Chain of length n+1: exact c_ind ===")
min_c_ch = 9.0; bn = 0
for n in range(1, 50):
    q = 1.0 / (n + 1)
    H0 = math.log2(n)
    c = (q*h_s(q) + q*(1-q)*H0) / (h_s(q) + q*(1-q)*H0)
    if c < min_c_ch: min_c_ch = c; bn = n
print(f"  Chain min c_ind = {min_c_ch:.6f} at n={bn}")
