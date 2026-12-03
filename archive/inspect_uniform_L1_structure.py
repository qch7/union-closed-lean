import math, numpy as np, torch

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def inspect_nodes(mu, n):
    """Return dict of (k, s_str) -> (q, C(s0,s1), H(s1), C - H1) for all active nodes."""
    N = 1 << n
    C = np.zeros((N, N), dtype=np.float64)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].reshape(1<<k, 2).sum(axis=1)
    out = {}
    for k in range(n-1, -1, -1):
        K = 1 << k
        m0 = ms[k+1].reshape(K, 2)[:, 0]; m1 = ms[k+1].reshape(K, 2)[:, 1]
        for s in range(K):
            if m0[s] > 1e-12 and m1[s] > 1e-12:
                q = m1[s] / ms[k][s]
                s_str = bin(s)[2:].zfill(k) if k > 0 else "root"
                out[(k+1, s_str)] = (q, C[2*s, 2*s+1], C[2*s+1, 2*s+1], C[2*s, 2*s+1] - C[2*s+1, 2*s+1])
        if k > 0:
            q = np.where(ms[k]>1e-15, m1/np.where(ms[k]>1e-15, ms[k], 1.0), 0.0)
            x = q[:, None]; y = q[None, :]
            mx = np.maximum(x, y); mn = np.minimum(x, y)
            xc = np.clip(mx, 1e-12, 1-1e-12)
            hb = np.where((mx<1e-12)|(mx>1-1e-12), 0.0, -xc*np.log2(xc)-(1-xc)*np.log2(1-xc))
            C4 = C.reshape(K, 2, K, 2)
            C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(0.0, y-x)*C4[:,0,:,1] + np.maximum(0.0, x-y)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return out

# 1. Inspect the LOWEST-violation subsets of {0,1}^4 with max_p < 0.50!
n = 4; N = 16
idx = np.arange(N); bmat = np.stack([((idx>>(3-k))&1).astype(float) for k in range(4)], axis=1)
low_list = []
for mask in range(1, 1 << N):
    sz = bin(mask).count('1')
    if sz < 2: continue
    mu = np.array([(mask>>u)&1 for u in range(N)], dtype=float) / sz
    ps = mu @ bmat
    if ps.max() < 0.50 - 1e-9:
        nodes = inspect_nodes(mu, n)
        mv = max(v[3] for v in nodes.values())
        low_list.append((mv, ps.max(), mask, ps, nodes))

low_list.sort(key=lambda t: t[0])
print(f"=== TOP 8 LOWEST-VIOLATION SUBSETS OF {{0,1}}^4 WITH max_p < 0.50 (out of {len(low_list)}) ===")
for mv, mp, mask, ps, nodes in low_list[:8]:
    supp = [bin(u)[2:].zfill(4) for u in range(N) if (mask>>u)&1]
    bad_nodes = [(k, s, round(v[0],3), round(v[3],4)) for (k,s), v in nodes.items() if v[3] > 1e-9]
    print(f"  viol={mv:.5f}, max_p={mp:.4f}, |S|={len(supp)}, p={np.round(ps,3)}, bad_nodes={bad_nodes}")
    print(f"    supp={supp}")

# 2. Check LP for weighted marginal sum_{i=1}^n w_i * (p_i - 0.5) >= 0 on ALL 174 3-bit Uniform (L1-como) sets!
#    Test candidate weights w_i:
#    w1: E[q_i * h(q_i)]
#    w2: E[q_i^2 * (1 - q_i)]
#    w3: p_i = E[q_i]
#    w4: E[q_i * (1 - q_i)]
#    w5: H(X_i | X_{<i})
#    w6: p_i * H(X_i | X_{<i})
#    w7: E[q_i^2]
#    w8: sum_{s} mu(s) * q(s) * 1_{q(s)>0}  (= p_i)
#    w9: H(X_i) = h(p_i)
print("\n=== CHECKING CANDIDATE WEIGHTS sum_i w_i * (p_i - 0.5) >= 0 ON ALL 3-BIT UNIFORM (L1-como) AND 4-BIT UC ===")
def eval_weights(mu, n):
    N = 1 << n
    idx = np.arange(N); bmat = np.stack([((idx>>(n-1-k))&1).astype(float) for k in range(n)], axis=1)
    p = mu @ bmat
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].reshape(1<<k, 2).sum(axis=1)
    w = {name: np.zeros(n) for name in ['qh', 'q2_1mq', 'p', 'q_1mq', 'Hcond', 'pHcond', 'q2', 'q_act', '1_qgehalf']}
    for k in range(n):
        K = 1 << k
        mk = ms[k]; m1 = ms[k+1].reshape(K, 2)[:, 1]
        q = np.where(mk>1e-15, m1/np.where(mk>1e-15, mk, 1.0), 0.0)
        hq = np.array([h_s(float(v)) for v in q])
        w['qh'][k] = np.sum(mk * q * hq)
        w['q2_1mq'][k] = np.sum(mk * (q**2) * (1 - q))
        w['p'][k] = p[k]
        w['q_1mq'][k] = np.sum(mk * q * (1 - q))
        w['Hcond'][k] = np.sum(mk * hq)
        w['pHcond'][k] = p[k] * np.sum(mk * hq)
        w['q2'][k] = np.sum(mk * (q**2))
        w['q_act'][k] = np.sum(mk * q * ((q > 1e-12) & (q < 1-1e-12)))
        w['1_qgehalf'][k] = np.sum(mk * (q >= 0.5 - 1e-12) * (q < 1-1e-12))
    return p, w

# Collect all 174 3-bit Uniform L1-como sets (size >= 2)
sets3 = []
for mask in range(1, 256):
    sz = bin(mask).count('1')
    if sz < 2: continue
    mu = np.array([(mask>>u)&1 for u in range(8)], dtype=float) / sz
    nodes = inspect_nodes(mu, 3)
    if all(v[3] <= 1e-9 for v in nodes.values()):
        sets3.append((mask, mu))

print(f"Testing on all {len(sets3)} 3-bit Uniform (L1-como) sets (size >= 2):")
for name in ['qh', 'q2_1mq', 'p', 'q_1mq', 'Hcond', 'pHcond', 'q2', 'q_act', '1_qgehalf']:
    min_ratio = 9.0; worst = None
    for mask, mu in sets3:
        p, w = eval_weights(mu, 3)
        sw = w[name].sum()
        if sw <= 1e-12: continue
        r = float((w[name] @ p) / sw)
        if r < min_ratio:
            min_ratio = r; worst = (mask, p)
    supp = [bin(u)[2:].zfill(3) for u in range(8) if (worst[0]>>u)&1]
    print(f"  {name:10s}: min weighted avg p = {min_ratio:.6f} at p={np.round(worst[1],3)}, supp={supp}")
