import math, numpy as np, torch

# 1. Exact check of 1-bit inequality:
#    y*h(x) + x*h(y) + (1 - c)*h(max(x, y)) >= h(x) + c*h(y)
#    <==>  c <= (y*h(x) + x*h(y) + h(max(x,y)) - h(x)) / (h(y) + h(max(x,y)))
#    Subject to (A): h(max(x,y)) <= h(y) AND x, y in {0} U [0.5, 1]!
def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

xs = [0.0] + list(np.linspace(0.5, 1.0, 201))
min_c1 = 9.0; w1 = None
min_c1_all = 9.0; w1_all = None
for x in xs:
    for y in xs:
        hx, hy, hm = h_s(x), h_s(y), h_s(max(x, y))
        den = hy + hm
        if den < 1e-12: continue
        c_val = (y*hx + x*hy + hm - hx) / den
        if c_val < min_c1_all: min_c1_all = c_val; w1_all = (x, y)
        if hm <= hy + 1e-12:
            if c_val < min_c1: min_c1 = c_val; w1 = (x, y)

print(f"1-bit J_1 (x,y in {{0}} U [0.5,1]):")
print(f"  WITH (A) [h(max)<=h(y)]: min c = {min_c1:.6f} at x={w1[0]:.4f}, y={w1[1]:.4f}")
print(f"  WITHOUT (A):             min c = {min_c1_all:.6f} at x={w1_all[0]:.4f}, y={w1_all[1]:.4f}")

# ALSO check: what about for ALL x, y in [0, 1] with (A) AND x, y in J_1? Already done.
# NOW check the EXACT multi-bit inequality:
#   K(mu0, mu1) + (1 - c)*C(mu0, mu1) >= H(mu0) + c*H(mu1)
#   <==> c <= (K + C - H0) / (H1 + C)
#   AND also when C > H0, we only need K >= c*(H0 + H1), i.e. c <= K / (H0 + H1)!
#   Combined exact c_MCI = min( (K + C - H0)/(H1 + C) if H0 >= C else K/(H0+H1) )!
#   Test EXHAUSTIVE 3-bit UC pairs (with A0 u A1 subset A1, AND all pairs with C <= H1)!
from test_cind_exhaustive import uc3, stats3, elems3

def eval_C_single(p0, p1, m):
    N = 1 << m
    C = np.zeros((N, N), dtype=np.float64)
    m0 = [None]*(m+1); m1 = [None]*(m+1); m0[m]=p0; m1[m]=p1
    for k in range(m-1, -1, -1):
        m0[k] = m0[k+1].reshape(1<<k, 2).sum(axis=1)
        m1[k] = m1[k+1].reshape(1<<k, 2).sum(axis=1)
    for k in range(m-1, -1, -1):
        K = 1<<k
        q0 = np.where(m0[k]>1e-15, m0[k+1].reshape(K,2)[:,1]/np.where(m0[k]>1e-15, m0[k], 1.0), 0.0)
        q1 = np.where(m1[k]>1e-15, m1[k+1].reshape(K,2)[:,1]/np.where(m1[k]>1e-15, m1[k], 1.0), 0.0)
        x = q0[:,None]; y = q1[None,:]
        mx = np.maximum(x,y); mn = np.minimum(x,y)
        hb = np.where((mx<1e-12)|(mx>1-1e-12), 0.0,
                      -np.clip(mx,1e-12,1-1e-12)*np.log2(np.clip(mx,1e-12,1-1e-12))
                      -np.clip(1-mx,1e-12,1-1e-12)*np.log2(np.clip(1-mx,1e-12,1-1e-12)))
        C4 = C.reshape(K,2,K,2)
        C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(y-x,0.0)*C4[:,0,:,1] + np.maximum(x-y,0.0)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return float(C[0,0])

dist3 = {}
for m in uc3:
    v = np.zeros(8); v[elems3[m]] = 1.0/len(elems3[m]); dist3[m] = v

min_c_ucpair = 9.0; w_uc = None
min_c_anyA = 9.0; w_anyA = None
for m0 in uc3:
    S0, H0, p0, Hv0 = stats3[m0]
    e0 = elems3[m0]
    for m1 in uc3:
        S1, H1, p1, Hv1 = stats3[m1]
        if H0 + H1 < 1e-12: continue
        C = eval_C_single(dist3[m0], dist3[m1], 3)
        if C > H1 + 1e-9: continue
        K = float(np.sum(p1 * Hv0 + p0 * Hv1))
        if H0 >= C:
            c_val = (K + C - H0) / (H1 + C) if (H1 + C) > 1e-12 else 9.0
        else:
            c_val = K / (H0 + H1)
        if c_val < min_c_anyA:
            min_c_anyA = c_val; w_anyA = (m0, m1, H0, H1, C, K)
        # Check if A0 u A1 subset A1:
        ok = True
        for a in e0:
            for b in elems3[m1]:
                if not ((m1 >> (a | b)) & 1): ok = False; break
            if not ok: break
        if ok and c_val < min_c_ucpair:
            min_c_ucpair = c_val; w_uc = (m0, m1, H0, H1, C, K)

print(f"\nEXHAUSTIVE 3-bit UC pairs:")
print(f"  Valid UC pairs (A0 u A1 subset A1): MIN c_MCI = {min_c_ucpair:.6f}")
m0, m1, H0, H1, C, K = w_uc
print(f"    H0={H0:.4f}, H1={H1:.4f}, C={C:.4f}, K={K:.4f}, A0={[bin(u)[2:].zfill(3) for u in elems3[m0]]}, A1={[bin(u)[2:].zfill(3) for u in elems3[m1]]}")
print(f"  ALL 3-bit UC pairs with C <= H1:    MIN c_MCI = {min_c_anyA:.6f}")
m0, m1, H0, H1, C, K = w_anyA
print(f"    H0={H0:.4f}, H1={H1:.4f}, C={C:.4f}, K={K:.4f}, A0={[bin(u)[2:].zfill(3) for u in elems3[m0]]}, A1={[bin(u)[2:].zfill(3) for u in elems3[m1]]}")
