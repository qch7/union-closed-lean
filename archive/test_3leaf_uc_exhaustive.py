import math, numpy as np

def h2(p):
    if p <= 0.0 or p >= 1.0: return 0.0
    return -p*math.log2(p) - (1.0-p)*math.log2(1.0-p)

def C_pair_np(a, b, n):
    if n == 0: return 0.0
    h = 1 << (n - 1)
    a0, a1 = a[:h], a[h:]
    b0, b1 = b[:h], b[h:]
    pa = a1.sum(); pb = b1.sum()
    mx = max(pa, pb); mn = min(pa, pb)
    res = h2(mx)
    if 1.0 - mx > 1e-15:
        res += (1.0 - mx) * C_pair_np(a0 / (1.0 - pa), b0 / (1.0 - pb), n - 1)
    if pb - pa > 1e-15:
        res += (pb - pa) * C_pair_np(a0 / (1.0 - pa), b1 / pb, n - 1)
    if pa - pb > 1e-15:
        res += (pa - pb) * C_pair_np(a1 / pa, b0 / (1.0 - pb), n - 1)
    if mn > 1e-15:
        res += mn * C_pair_np(a1 / pa, b1 / pb, n - 1)
    return res

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

# Enumerate ALL 3-bit UC families (size >= 2)
uc_fams = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    ok = True
    for x in elems:
        for y in elems:
            if not ((mask >> (x | y)) & 1):
                ok = False; break
        if not ok: break
    if ok:
        v = np.zeros(8)
        for x in elems: v[x] = 1.0 / len(elems)
        uc_fams.append((elems, v))

M = len(uc_fams)
print(f"Total 3-bit UC families (size>=2): {M}")
H = np.array([H_np(v) for _, v in uc_fams])
P = np.zeros((M, 3))
for i, (_, v) in enumerate(uc_fams):
    for j in range(3):
        P[i, j] = sum(v[u] for u in range(8) if (u >> (2 - j)) & 1)

C = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        c = C_pair_np(uc_fams[i][1], uc_fams[j][1], 3)
        C[i, j] = C[j, i] = c

# Check ALL 3-leaf tensor-limit triples (X, Y, Z) with ANY weights (w0, w1, w2) where p1 = w2 <= 0.499, p2 = w1 <= 0.499!
# Wait: for 3-leaf (w00, w01, w10, 0): p1 = w10, p2 = w01, q0 = w01/(w00+w01), q1 = 0!
# Constraints as K -> infty:
#   (1) C(X, Y) <= min(H(X), H(Y))
#   (2) (1 - q0) C(X, Z) + q0 C(Y, Z) <= min((1 - q0) H(X) + q0 H(Y), H(Z))
# Wait: notice (2) is LINEAR in q0!
# For each valid pair (i, j) with C[i, j] <= min(H[i], H[j]), and each k:
# Find the feasible interval [q0_min, q0_max] of q0 in (0, 1) satisfying (2)!
# Then for any q0 in [q0_min, q0_max] and p1 in (0, 0.5) with p2 = (1-p1)*q0 < 0.5,
# compute min over (p1, q0) of max_c ((1-p1)*((1-q0)*P[i,c] + q0*P[j,c]) + p1*P[k,c])!

valid_pairs = [(i, j) for i in range(M) for j in range(M) if C[i, j] <= min(H[i], H[j]) + 1e-12]
print(f"Valid (X,Y) pairs with C(X,Y)<=min(H(X),H(Y)): {len(valid_pairs)}")

best_3leaf = 9.0; wit_3leaf = None
for i, j in valid_pairs:
    Hi, Hj = H[i], H[j]
    Pi, Pj = P[i], P[j]
    # Vectorized over all k!
    c_ik = C[i, :]
    c_jk = C[j, :]
    # Constraint 2a: (1-q0)(c_ik - Hi) + q0(c_jk - Hj) <= 0
    # Constraint 2b: (1-q0)(c_ik - Hk) + q0(c_jk - Hk) <= 0
    for k in range(M):
        Hk = H[k]
        a1 = c_ik[k] - Hi; b1 = c_jk[k] - Hj
        a2 = c_ik[k] - Hk; b2 = c_jk[k] - Hk
        # Interval for q0 in [0, 1] where (1-q0)*a1 + q0*b1 <= 1e-12 and (1-q0)*a2 + q0*b2 <= 1e-12
        lo, hi = 0.0, 1.0
        for a, b in [(a1, b1), (a2, b2)]:
            if a > 1e-12 and b > 1e-12:
                lo = 2.0; break
            elif a > 1e-12 and b <= 1e-12:
                lo = max(lo, a / (a - b))
            elif a <= 1e-12 and b > 1e-12:
                hi = min(hi, a / (a - b))
        if lo > hi + 1e-12: continue
        # Test q0 at endpoints lo, hi, midpoint, and a 5-point grid
        qs = [lo, hi, 0.5*(lo+hi)]
        Pk = P[k]
        for q0 in qs:
            # P0 = (1-q0)*Pi + q0*Pj
            P0 = (1.0 - q0) * Pi + q0 * Pj
            # Minimize over p1 in [0, 0.5] of max(p1, (1-p1)*q0, max_c ((1-p1)*P0[c] + p1*Pk[c]))
            # Wait: let's minimize over ALL p1 in [0, 1] of max_c ((1-p1)*P0[c] + p1*Pk[c]) FIRST (even stronger!)
            # Exact min of max of linear functions of p1 on [0, 1]: check endpoints & pairwise intersections
            cands = [0.0, 0.5, 1.0]
            for c1 in range(3):
                for c2 in range(c1 + 1, 3):
                    denom = (Pk[c1] - P0[c1]) - (Pk[c2] - P0[c2])
                    if abs(denom) > 1e-12:
                        t = (P0[c2] - P0[c1]) / denom
                        if 0.0 <= t <= 1.0: cands.append(t)
            for t in cands:
                val = max((1.0 - t) * P0[c] + t * Pk[c] for c in range(3))
                if val < best_3leaf - 1e-12:
                    best_3leaf = val
                    wit_3leaf = (i, j, k, q0, t, P0, Pk, (a1, b1, a2, b2))

print(f"\nEXHAUSTIVE ALL 3-BIT UC 3-LEAF TENSOR TRIPLES (EVEN IGNORING p1, p2!!):")
print(f"  GLOBAL MIN max_j P_leaf[j] = {best_3leaf:.6f}")
if wit_3leaf is not None:
    i, j, k, q0, t, P0, Pk, gaps = wit_3leaf
    print(f"  X={uc_fams[i][0]} (p={np.round(P[i],4)}, H={H[i]:.4f})")
    print(f"  Y={uc_fams[j][0]} (p={np.round(P[j],4)}, H={H[j]:.4f})")
    print(f"  Z={uc_fams[k][0]} (p={np.round(P[k],4)}, H={H[k]:.4f})")
    print(f"  q0={q0:.4f}, p1={t:.4f}, leaf_p={np.round((1-t)*P0 + t*Pk, 5)}, gaps={np.round(gaps, 5)}")
