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

# TEST 1: Check ALL 3-leaf single-order J_n trees:
#   mu_0 = delta_0 \otimes Z^K, mu_1 = (1-q1) delta_0 \otimes X^K + q1 delta_1 \otimes Y^K
#   Constraints (strict for finite K):
#     C(X, Y) <= min(H(X), H(Y))
#     (1-q1) C(X, Z) + q1 C(Y, Z) < min((1-q1) H(X) + q1 H(Y), H(Z))
#   Marginals: p_bit1 = p1, p_bit2 = p1 * q1, p_leaf = (1-p1) P[Z] + p1 ((1-q1) P[X] + q1 P[Y])
#   ALSO test Symmetrized Product at p1 = 0.5!
valid_pairs = [(i, j) for i in range(M) for j in range(M) if C[i, j] <= min(H[i], H[j]) + 1e-12]

best_J = 9.0; wit_J = None
best_sym = 9.0; wit_sym = None
best_J_allorder = 9.0; wit_ao = None

for i, j in valid_pairs:
    Hi, Hj = H[i], H[j]
    Pi, Pj = P[i], P[j]
    for k in range(M):
        Hk = H[k]
        a1 = C[i, k] - Hi; b1 = C[j, k] - Hj
        a2 = C[i, k] - Hk; b2 = C[j, k] - Hk
        lo, hi = 0.0, 1.0
        for a, b in [(a1, b1), (a2, b2)]:
            if a > 1e-12 and b > 1e-12:
                lo = 2.0; break
            elif a > 1e-12 and b <= 1e-12:
                lo = max(lo, a / (a - b))
            elif a <= 1e-12 and b > 1e-12:
                hi = min(hi, a / (a - b))
        if lo > hi - 1e-9: continue # need strict interior (or boundary with slack)
        Pk = P[k]
        # Check whether swap(bit1, bit2) ALSO holds: requires C(Z, X) <= min(H(Z), H(X))!
        ao_ok = (C[i, k] <= min(Hi, Hk) + 1e-12)
        for q1 in [lo + 1e-6, hi - 1e-6, 0.5*(lo+hi)]:
            if q1 < 0.0 or q1 > 1.0: continue
            P1 = (1.0 - q1) * Pi + q1 * Pj
            # Symmetrized Product: p1 = 0.5 (with bit2 marginal = 0.5 * q1 <= 0.5!)
            sym_val = max(0.5 * q1, max(0.5 * Pk[c] + 0.5 * P1[c] for c in range(3)))
            if sym_val < best_sym - 1e-12:
                best_sym = sym_val
                wit_sym = (i, j, k, q1, P1, Pk)
            # Full Conjecture J: minimize over p1 in [0, 0.5] of max(p1, p1*q1, max_c ((1-p1)*Pk[c] + p1*P1[c]))
            cands = [0.0, 0.5]
            for c1 in range(3):
                # intersection with p1
                denom = 1.0 - (P1[c1] - Pk[c1])
                if abs(denom) > 1e-12:
                    t = Pk[c1] / denom
                    if 0.0 <= t <= 0.5: cands.append(t)
                for c2 in range(c1 + 1, 3):
                    denom = (P1[c1] - Pk[c1]) - (P1[c2] - Pk[c2])
                    if abs(denom) > 1e-12:
                        t = (Pk[c2] - Pk[c1]) / denom
                        if 0.0 <= t <= 0.5: cands.append(t)
            for t in cands:
                val = max(t, t * q1, max((1.0 - t) * Pk[c] + t * P1[c] for c in range(3)))
                if val < best_J - 1e-12:
                    best_J = val
                    wit_J = (i, j, k, q1, t, P1, Pk)
                if ao_ok and val < best_J_allorder - 1e-12:
                    best_J_allorder = val
                    wit_ao = (i, j, k, q1, t, P1, Pk)

print(f"1) Single-order 3-leaf J_n (over 3-bit UC leaves): MIN max_p = {best_J:.6f}")
if wit_J:
    i, j, k, q1, t, P1, Pk = wit_J
    print(f"   X={uc_fams[i][0]}, Y={uc_fams[j][0]}, Z={uc_fams[k][0]}")
    print(f"   p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")

print(f"\n2) Symmetrized Product (p1=0.5) on 3-leaf: MIN max (p0+p1)/2 = {best_sym:.6f}")
if wit_sym:
    i, j, k, q1, P1, Pk = wit_sym
    print(f"   X={uc_fams[i][0]}, Y={uc_fams[j][0]}, Z={uc_fams[k][0]}")
    print(f"   q1={q1:.4f}, avg_p={np.round(0.5*Pk + 0.5*P1, 5)}")

print(f"\n3) WITH swap(bit1, bit2) constraint C(X,Z)<=min(H(X),H(Z)): MIN max_p = {best_J_allorder:.6f}")
if wit_ao:
    i, j, k, q1, t, P1, Pk = wit_ao
    print(f"   X={uc_fams[i][0]}, Y={uc_fams[j][0]}, Z={uc_fams[k][0]}")
    print(f"   p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")

# TEST 4: ITERATED AMPLIFICATION of single-order J_n!!
# Can we chain K-level mixtures of 3-bit UC leaves to drive max_p way below 0.484?!
# Wait: look at ANY distribution W over the 113 3-bit UC families (as a depth-d binary tree in J_n)!
# Actually, let's check a 1-step greedy / LP amplification:
# Maintain a pool of distributions D_1, ..., D_L in J (each represented by a weight vector over the 113 UC families,
# OR directly track exact (p_vec, H, C_matrix) for 1-level mixtures of the 113 UC families!).
# Wait: for ANY depth-1 mixture M = (1-q) delta_0 \otimes A^K + q delta_1 \otimes B^K (with C(A,B) <= min(H(A),H(B))),
# what is C(M_1, M_2) per copy K?!
# It's (1-max(q1,q2)) C(A1,A2) + (q2-q1)+ C(A1,B2) + (q1-q2)+ C(B1,A2) + min(q1,q2) C(B1,B2)!
# Let's check if a 2-step (depth-3, 4-leaf or 8-leaf) construction using our 113 UC families goes BELOW 0.484!
# Even simpler: check ALL convex combinations of our 113 UC families that can be realized as a RIGHT-COMB tree:
#   mu_0 = Z_1, mu_1 = (1-q1) Z_2 + q1 ((1-q2) Z_3 + q2 Z_4) ...
# Wait: let's check a 4-leaf right-comb (Z_0 on 0, and on 1 we have (Z_1 on 0, (X, Y) on 1))!
# Specifically, take X=[0,1,5], Y=[4,5,7], Z=[0,2,7] and ALSO try ALL 113 families as a 4th leaf W!
print("\n4) Testing 4-leaf right-comb amplification starting from the killer triple (X, Y, Z):")
# Build a pool of 20 best 2-leaf mixtures (p_vec, H, C_to_all_113)
# First: can we even beat 0.484 with a 3-leaf tree where X, Y, Z are NOT uniform UC, or with 4-leaf UC?
# Let's test 4-leaf trees where left = (1-q0) A + q0 B, right = (1-q1) C_ + q1 D, with A,B,C_,D in top low-p 3-bit UC!
# Filter to 3-bit UC families with min(p) <= 0.4 and H >= 1.5
cand_idx = [idx for idx in range(M) if P[idx].min() <= 0.35 and H[idx] >= 1.5]
print(f"   Candidate low-p 3-bit UC families: {len(cand_idx)}")
