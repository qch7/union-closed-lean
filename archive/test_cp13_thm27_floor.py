import math, numpy as np, torch

torch.set_num_threads(4)

def h2_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def eval_thm27_exact(probs, n, theta=0.5):
    """Exact evaluation of H(mu), H(Z_0), E_S[H(Z_S)], H(Z_th), I_full, I_thm25, I_thm27."""
    N = 1 << n
    states = np.arange(N)
    nz = probs > 1e-15
    st = states[nz]; pr = probs[nz]
    H_mu = float(-np.sum(pr * np.log2(pr)))

    # Z_0 (theta = 0)
    z0 = np.zeros(N)
    for i in range(len(st)):
        for j in range(len(st)):
            z0[st[i] | st[j]] += pr[i] * pr[j]
    z0_nz = z0[z0 > 1e-15]
    H_Z0 = float(-np.sum(z0_nz * np.log2(z0_nz)))

    # E_S[H(Z_S)] and H(Z_th)
    E_HZS = 0.0
    Z_dist = np.zeros(N)
    for S in range(N):
        wS = (theta ** bin(S).count("1")) * ((1.0 - theta) ** (n - bin(S).count("1")))
        keys = st & S
        z_S = np.zeros(N)
        for k in np.unique(keys):
            idx = np.where(keys == k)[0]
            pk = pr[idx]; denom = pk.sum()
            for ii in idx:
                for jj in idx:
                    z_S[st[ii] | st[jj]] += pr[ii] * pr[jj] / denom
        zS_nz = z_S[z_S > 1e-15]
        E_HZS += wS * float(-np.sum(zS_nz * np.log2(zS_nz)))
        Z_dist += wS * z_S
    Zd_nz = Z_dist[Z_dist > 1e-15]
    H_Z = float(-np.sum(Zd_nz * np.log2(Zd_nz)))
    I_full = H_Z - E_HZS

    # Theorem 27: sum_i I(Z_i; S_i | S_<i, A_{T_<i})
    I_thm27 = 0.0
    for i in range(n):
        n_gt = n - 1 - i
        for S_lt in range(1 << i):
            w_lt = (theta ** bin(S_lt).count("1")) * ((1.0 - theta) ** (i - bin(S_lt).count("1")))
            keys_lt = st & S_lt
            for u in np.unique(keys_lt):
                idx_u = np.where(keys_lt == u)[0]
                pu = pr[idx_u]; P_u = pu.sum()
                p_iu = pu[((st[idx_u] >> i) & 1) == 1].sum() / P_u
                if p_iu <= 1e-12 or p_iu >= 1.0 - 1e-12: continue
                r_iu = 0.0
                for s_gt in range(1 << n_gt):
                    S_gt = s_gt << (i + 1)
                    w_gt = (theta ** bin(s_gt).count("1")) * ((1.0 - theta) ** (n_gt - bin(s_gt).count("1")))
                    keys_gt = st[idx_u] & S_gt
                    for v in np.unique(keys_gt):
                        idx_v = idx_u[keys_gt == v]
                        pv = pr[idx_v]; P_v = pv.sum()
                        q_v = pv[((st[idx_v] >> i) & 1) == 1].sum() / P_v
                        r_iu += w_gt * (P_v / P_u) * (2.0 * q_v - q_v * q_v)
                I_thm27 += w_lt * P_u * (h2_s(theta * p_iu + (1.0 - theta) * r_iu) - theta * h2_s(p_iu) - (1.0 - theta) * h2_s(r_iu))
    return H_mu, H_Z0, E_HZS, I_full, I_thm27

print("=== THEOREM 27 EFFICIENCY ON CLASSIC UC FAMILIES & HARD DISTRIBUTIONS (theta=0.5) ===", flush=True)
def make_uc_dist(elems, n):
    v = np.zeros(1 << n)
    for x in elems: v[x] = 1.0 / len(elems)
    return v

cases = [
    ("Cube {0,1}^4", make_uc_dist(list(range(16)), 4), 4),
    ("Chain C_5 (4-bit)", make_uc_dist([0, 1, 3, 7, 15], 4), 4),
    ("A_3 ({0}{0,1}^3 U 1111)", make_uc_dist([0,1,2,3,4,5,6,7,15], 4), 4),
    ("K_{2,3} (5-bit)", make_uc_dist([0,1,2,3] + [3 | (b << 2) for b in range(1, 8)], 5), 5),
    ("Moffat-like 4-bit (q=0.36, lam=0.05)", None, 4),
]
# Build Moffat-like 4-bit
mof = np.zeros(16)
q = 0.36; lam = 0.05
for x in range(8):
    w = bin(x).count("1")
    mof[x] = (1 - lam) * (q**w) * ((1-q)**(3-w))
mof[15] += lam
cases[-1] = ("Moffat-like 4-bit (q=0.36, lam=0.05)", mof, 4)

for name, dist, n in cases:
    H_mu, H_Z0, E_HZS, I_full, I_27 = eval_thm27_exact(dist, n, theta=0.5)
    pct = 100.0 * I_27 / I_full if I_full > 1e-12 else 100.0
    print(f"  {name:36s}: H={H_mu:.4f} | H(Z0)-H={H_Z0-H_mu:+.5f} | E[H(ZS)]-H={E_HZS-H_mu:+.5f} | I_full={I_full:.5f} | Thm27={I_27:.5f} ({pct:.1f}%)", flush=True)
