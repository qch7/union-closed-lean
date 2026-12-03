import math
import numpy as np
import torch

def h_np(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

# Exact pairwise V(nu_a, nu_b) for any two 2-bit distributions nu_a, nu_b on {00, 01, 10, 11}
def V_pair_nbits(nu_a, nu_b, m):
    N = 1 << m
    def get_qs(mu):
        qs = []
        for k in range(m):
            K = 1 << k; rem = N // (2 * K)
            m_k1 = mu.reshape(2 * K, rem).sum(axis=1).reshape(K, 2)
            m_k = m_k1.sum(axis=1)
            q = np.where(m_k > 1e-15, m_k1[:, 1] / np.where(m_k > 1e-15, m_k, 1.0), 0.0)
            qs.append(q)
        return qs
    qa = get_qs(nu_a); qb = get_qs(nu_b)
    V = np.zeros((N, N))
    for k in range(m - 1, -1, -1):
        K = 1 << k
        V4 = V.reshape(K, 2, K, 2)
        Vn = np.zeros((K, K))
        for s1 in range(K):
            x = qa[k][s1]
            for s2 in range(K):
                y = qb[k][s2]
                v00, v01, v10, v11 = V4[s1, 0, s2, 0], V4[s1, 0, s2, 1], V4[s1, 1, s2, 0], V4[s1, 1, s2, 1]
                dV = v00 + v11 - v01 - v10
                t_lo = max(0.0, 1.0 - x - y)
                t_hi = 1.0 - max(x, y)
                t_unc = 1.0 / (1.0 + 2.0 ** np.clip(-dV, -40.0, 40.0))
                t = min(max(t_unc, t_lo), t_hi)
                Vn[s1, s2] = h_np(1.0 - t) + t*v00 + max(0.0, 1-x-t)*v01 + max(0.0, 1-y-t)*v10 + max(0.0, t+x+y-1)*v11
        V = Vn
    return V[0, 0]

# WAIT A SECOND! Look at the M -> inf limit of a Depth-d prefix tree followed by nu_leaf^{\otimes M} (each leaf is an m-bit dist with V(nu, nu) == H(nu))!
# Because every leaf suffix is repeated M -> inf times:
# At EVERY internal prefix node (k, s), H_{k+1}(s0) + H_{k+1}(s1) - 2 V_{k+1}(s0, s1) scales as M * Delta_k(s)!
# - If Delta_k(s) > 0: q_k(s) can be ANY number in (0, 1) (even arbitrarily close to 0!!)!
# - If Delta_k(s) == 0: q_k(s) >= 1/2 (or 0)!
# - If Delta_k(s) < 0: q_k(s) MUST be 0 or 1!
# EVEN SIMPLER: For a 1-bit prefix (K=2 leaves: nu_0 and nu_1):
#   If H(nu_0) + H(nu_1) - 2 V(nu_0, nu_1) > 0, then we can pick ANY q_1 in (0, 1) (including q_1 -> 0+!!)!
#   WAIT A SECOND!! IF q_1 -> 0+, THEN THE MARGINALS OF THE MIXTURE APPROACH THE MARGINALS OF nu_0!!
#   AND ON nu_0, WE ALREADY HAVE V(nu_0, nu_0) == H(nu_0) (SO max p_i(nu_0) >= 0.5 for m <= 3)!!
#   WAIT A SECOND! WHAT IF q_1 IS FINITE (SAY q_1 = 0.4), SO WE AVERAGE (1 - q_1) * p(nu_0) + q_1 * p(nu_1)??
#   CHECK THAT RIGHT NOW!!
#   Take m = 2:
#     nu_0 = {00, 01, 11} with weights (1/3, 1/3, 1/3): p(nu_0) = (1/3, 2/3)!!
#     nu_1 = {01, 10}     with weights (1/2, 1/2):      p(nu_1) = (1/2, 1/2)!!
#     Wait: (1-q)*(2/3) + q*(1/2) > 1/2 ALWAYS!
#   WHAT ABOUT nu_1 = {00, 10} (p = (1/2, 0)) AND nu_0 = {00, 01, 11} (p = (1/3, 2/3))?!
#   CHECK H(nu_0) + H(nu_1) - 2 V(nu_0, nu_1)!!
nu_chain = np.array([1/3, 1/3, 0.0, 1/3]) # {00, 01, 11}, p = (1/3, 2/3)
nu_anti  = np.array([0.0, 0.5, 0.5, 0.0]) # {01, 10},     p = (1/2, 1/2)
nu_b0    = np.array([0.5, 0.0, 0.5, 0.0]) # {00, 10},     p = (1/2, 0)
nu_00    = np.array([1.0, 0.0, 0.0, 0.0]) # {00},         p = (0, 0)
nu_10    = np.array([0.0, 0.0, 1.0, 0.0]) # {10},         p = (1, 0)
nu_01    = np.array([0.0, 1.0, 0.0, 0.0]) # {01},         p = (0, 1)
nu_11    = np.array([0.0, 0.0, 0.0, 1.0]) # {11},         p = (1, 1)

bank = [("chain", nu_chain), ("anti", nu_anti), ("b0", nu_b0), ("00", nu_00), ("10", nu_10), ("01", nu_01), ("11", nu_11)]
print("=== Pairwise H(a)+H(b)-2V(a,b) on 2-bit V==H atoms ===")
for n1, a in bank:
    Ha = -sum(p*math.log2(p) for p in a if p > 0)
    for n2, b in bank:
        if n1 > n2: continue
        Hb = -sum(p*math.log2(p) for p in b if p > 0)
        Vab = V_pair_nbits(a, b, 2)
        delta = Ha + Hb - 2*Vab
        if abs(delta) > 1e-6:
            pa = [a[2]+a[3], a[1]+a[3]]
            pb = [b[2]+b[3], b[1]+b[3]]
            print(f"  ({n1:5s}, {n2:5s}): Ha={Ha:.3f}, Hb={Hb:.3f}, Vab={Vab:.3f}, Delta={delta:+.4f} | pa={np.round(pa,3)}, pb={np.round(pb,3)}")

# NOW TEST: 2-bit blocks, K = 2 components! Can ANY two m=2 distributions nu_0, nu_1 with V(nu_i,nu_i)==H(nu_i)
# have Delta = H(nu_0)+H(nu_1)-2V(nu_0,nu_1) > 0 AND some q in (0, 0.5) such that max_r [(1-q)p_r(nu_0) + q p_r(nu_1)] < 0.5?!
print("\n=== TEST: 1-bit prefix (q < 0.5) + M copies of m=2 or m=3 block! ===")
# Check ALL pairs of m=2 atoms from a rich grid of V==H 2-bit distributions!
atoms2 = []
for a0 in [0.0, 1.0]: # placeholder
    pass
# Build 200 random valid m=2 and m=3 V==H distributions!
for m in [2, 3]:
    N = 1 << m
    idx_a = np.arange(N)
    bmat = np.stack([((idx_a >> (m - 1 - k)) & 1).astype(np.float64) for k in range(m)], axis=1)
    rng = np.random.default_rng(100 + m)
    atoms = []
    for _ in range(250):
        # random bottom-up V==H tree
        q_list = [None]*m
        Hn = np.zeros(N); Vn = np.zeros((N, N))
        for k in range(m - 1, -1, -1):
            K = 1 << k
            qk = np.zeros(K); Hk = np.zeros(K)
            for s in range(K):
                rhs = Hn[2*s] + Hn[2*s+1] - 2*Vn[2*s, 2*s+1]
                qmin = 1.0 / (1.0 + 2.0 ** np.clip(rhs, -40, 40))
                r = rng.random()
                if r < 0.30: qk[s] = 0.0
                elif r < 0.45: qk[s] = 1.0
                elif r < 0.85: qk[s] = qmin
                else: qk[s] = qmin + (1 - qmin) * rng.random()
                Hk[s] = h_np(qk[s]) + (1 - qk[s])*Hn[2*s] + qk[s]*Hn[2*s+1]
            Vk = np.zeros((K, K))
            for s1 in range(K):
                x = qk[s1]
                for s2 in range(s1, K):
                    y = qk[s2]
                    dV = Vn[2*s1,2*s2]+Vn[2*s1+1,2*s2+1]-Vn[2*s1,2*s2+1]-Vn[2*s1+1,2*s2]
                    t = min(max(1/(1+2**np.clip(-dV,-40,40)), max(0,1-x-y)), 1-max(x,y))
                    val = h_np(1-t) + t*Vn[2*s1,2*s2] + max(0,1-x-t)*Vn[2*s1,2*s2+1] + max(0,1-y-t)*Vn[2*s1+1,2*s2] + max(0,t+x+y-1)*Vn[2*s1+1,2*s2+1]
                    Vk[s1, s2] = Vk[s2, s1] = val
            q_list[k] = qk; Hn = Hk; Vn = Vk
        mu = np.ones(1)
        for k in range(m):
            mu = np.stack([mu*(1-q_list[k]), mu*q_list[k]], axis=1).reshape(-1)
        atoms.append((mu, Hn[0], mu @ bmat))

    # Now check ALL pairs (a, b) with H(a)+H(b)-2V(a,b) > 1e-4!
    # For each such pair, minimize max(q, max_r ((1-q)pa_r + q pb_r)) over q in (0, 0.5)!
    best_p = 1.0; best_pair = None
    for i in range(len(atoms)):
        mua, Ha, pa = atoms[i]
        for j in range(i + 1, len(atoms)):
            mub, Hb, pb = atoms[j]
            # Quick lower bound on achievable max_p: min_{q in [0, 0.5]} max(q, max_r ((1-q)pa_r + q pb_r))
            # Check grid of q
            qs_g = np.linspace(0.01, 0.49, 49)
            mvals = np.maximum(qs_g, np.max((1 - qs_g)[:, None]*pa[None, :] + qs_g[:, None]*pb[None, :], axis=1))
            if mvals.min() >= best_p:
                continue
            Vab = V_pair_nbits(mua, mub, m)
            delta = Ha + Hb - 2*Vab
            if delta > 1e-4:
                best_p = float(mvals.min())
                q_opt = float(qs_g[np.argmin(mvals)])
                best_pair = (delta, q_opt, pa, pb, mua, mub, Ha, Hb, Vab)
    if best_pair is None:
        print(f"  m={m}: NO pair achieved max_p < 1.0 with Delta > 0!")
    else:
        delta, q_opt, pa, pb, mua, mub, Ha, Hb, Vab = best_pair
        print(f"  m={m}: FOUND! max_p = {best_p:.6f} at q={q_opt:.3f}, Delta={delta:+.4f} (Ha={Ha:.3f}, Hb={Hb:.3f}, Vab={Vab:.3f})")
        print(f"       pa={np.round(pa,3)}, pb={np.round(pb,3)}")
        sa = [(bin(u)[2:].zfill(m), round(float(mua[u]), 3)) for u in range(N) if mua[u] > 1e-3]
        sb = [(bin(u)[2:].zfill(m), round(float(mub[u]), 3)) for u in range(N) if mub[u] > 1e-3]
        print(f"       supp_a={sa}")
        print(f"       supp_b={sb}")
