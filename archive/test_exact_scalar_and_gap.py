import math, random, numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

# 1. Exact 1-bit scalar constant c* for:
#    E[h(2Q - Q^2)] <= E[h(Q)]  ==>  E[Q * h(Q)] >= c* * E[h(Q)]
#    AND for 2-variable independent (Q1, Q2):
#    E[h(Q1 + Q2 - Q1*Q2)] <= E[h(Q1)]  ==>  E[Q2 * h(Q1)] >= c** * E[h(Q1)]!
qs = np.linspace(1e-6, 1.0 - 1e-6, 2000)
hq = np.array([h(q) for q in qs])
h2q = np.array([h(2*q - q*q) for q in qs])
# Minimize (q * h(q) + lam * (h(2q-q^2) - h(q))) / h(q) over q, maximize over lam >= 0!
best_c1 = 0.0; best_lam = 0.0
for lam in np.linspace(0.0, 3.0, 3001):
    val = np.min(qs + lam * (h2q - hq) / np.maximum(hq, 1e-12))
    if val > best_c1:
        best_c1 = val; best_lam = lam
print(f"=== 1. 1-BIT SCALAR BOUND ===")
print(f"  Exact c* (1-var E[Q h(Q)] / E[h(Q)] given E[h(2Q-Q^2)]<=E[h(Q)]) = {best_c1:.6f} (at lam={best_lam:.4f})")
print(f"  Compare (3 - sqrt(5))/2 = {(3 - math.sqrt(5))/2:.6f}")

# 2. Check 2-var independent: E[h(Q1 + Q2 - Q1*Q2)] <= E[h(Q1)] ==> E[Q2]*E[h(Q1)] >= c2 * E[h(Q1)]!
#    Wait: E[Q2] * E[h(Q1)] / E[h(Q1)] is JUST E[Q2] = p_k!!
#    And E[h(Q1 + Q2 - Q1*Q2)] <= E[h(Q1)] ==> E[Q] >= (3-sqrt(5))/2 IS LITERALLY GILMER/AHS/CL/SAWIN!!
#    WHAT ABOUT E[Q1 * h(Q2)] vs E[Q1] * E[h(Q1)]?!
#    Wait: for i.i.d. Q1, Q2: E[Q1 * h(Q2)] = E[Q1] * E[h(Q1)] = p_k * H(A_k | A_<k)!!
#    WAIT A SECOND!! CHECK THAT!!
#    For i.i.d. Q1, Q2 ~ q_k(U):
#       E[h(Q1 + Q2 - Q1*Q2)] <= E[h(Q1)]
#       DOES THAT IMPLY  E[Q1] * E[h(Q1)] >= c2 * E[h(Q1)]?
#       YES, dividing by E[h(Q1)] that's just E[Q1] >= c2 = (3-sqrt(5))/2 (WAIT: only for ONE bit!
#       When SUMMED over k = 1..n, each bit k has its OWN p_k = E[Q_k] and H_k = E[h(Q_k)]!!).
#    NOW CHECK THE SUMMED 2-VARIABLE VERSION:
#       If sum_k E[h(Q1_k + Q2_k - Q1_k*Q2_k)] <= sum_k E[h(Q1_k)],
#       what is the MINIMUM of  [ sum_k E[Q1_k] * E[h(Q1_k)] ] / [ sum_k E[h(Q1_k)] ] ?!
#    Let's check on 2-point distributions for each bit k:
#       In fact, if bit k has deterministic q_k = p_k, then E[Q_k]*E[h(Q_k)] = p_k h(p_k),
#       so the 2-bit mixture (p_1, p_2) minimizes (w1 p1 h(p1) + w2 p2 h(p2)) / (w1 h(p1) + w2 h(p2))
#       subject to w1(h(2p1-p1^2)-h(p1)) + w2(h(2p2-p2^2)-h(p2)) <= 0!
#    Wait: THAT IS EXACTLY best_c1 ABOVE!!
#    NOW CHECK IF Q_k IS *RANDOM* (NON-DETERMINISTIC) ON EACH BIT k!!
#    Let Q_k take values (a, b) with prob (t, 1-t)!
#    Compute:
#       LHS_k = E[h(Q1 + Q2 - Q1 Q2)] - E[h(Q)]
#       OBJ_k = E[Q] * E[h(Q)] - c * E[h(Q)] = (E[Q] - c) * E[h(Q)]!
#    WAIT A SECOND!! TEST IF (E[Q] - c)*E[h(Q)] + lam * (E[h(Q1+Q2-Q1Q2)] - E[h(Q)]) >= 0 FOR ALL RANDOM Q!!
print("\n=== 2. DOES GILMER'S 1-BIT LEMMA ALREADY PROVE sum H_k p_k >= 0.381966 H(F) FOR ALL ORDERS?! ===")
# Test over 50,000 random 2-point and 3-point distributions Q in [0, 1]!
rng = np.random.default_rng(42)
# Check lam = best_lam first, then optimize lam!
# For a fixed c and lam, minimize over random Q:
#   F(Q; c, lam) = (E[Q] - c) * E[h(Q)] + lam * (E[h(Q1 + Q2 - Q1*Q2)] - E[h(Q)])
# Normalize by E[h(Q)]!
def eval_min_2pt(lam, Nsamp=50000):
    a = rng.uniform(0, 1, Nsamp)
    b = rng.uniform(0, 1, Nsamp)
    t = rng.uniform(0, 1, Nsamp)
    vh = np.vectorize(h)
    ha = vh(a); hb = vh(b)
    Eh = t * ha + (1 - t) * hb
    EQ = t * a + (1 - t) * b
    h_aa = vh(2*a - a*a); h_bb = vh(2*b - b*b); h_ab = vh(a + b - a*b)
    EhU = t*t*h_aa + 2*t*(1-t)*h_ab + (1-t)*(1-t)*h_bb
    # Need EQ + lam * (EhU - Eh) / Eh
    mask = Eh > 1e-6
    vals = EQ[mask] + lam * (EhU[mask] - Eh[mask]) / Eh[mask]
    bi = int(np.argmin(vals))
    return float(vals[bi]), (float(a[mask][bi]), float(b[mask][bi]), float(t[mask][bi]), float(EQ[mask][bi]), float(EhU[mask][bi]/Eh[mask][bi]))

best_c2 = 0.0; best_l2 = 0.0; best_w2 = None
for lam in np.linspace(0.4, 1.5, 45):
    v, w = eval_min_2pt(lam, Nsamp=40000)
    if v > best_c2:
        best_c2 = v; best_l2 = lam; best_w2 = w
print(f"  2-point random Q: max_lam min_Q [E[Q] + lam*(E[h(Q1vQ2)]-E[h(Q)])/E[h(Q)]] = {best_c2:.6f} (at lam={best_l2:.4f})")
print(f"    tightest wit (a, b, t, EQ, EhU/Eh) = {tuple(round(x, 4) for x in best_w2)}")

# 3. NOW CHECK: CAN *ANY* FINITE JOIN-SEMILATTICE L HAVE R_self(L) < 0.43?!
#    Test DIRECT SA over ARBITRARY FINITE JOIN-SEMILATTICES (via closure operators / Moore families)
#    AND test glued/skewed distributive lattices of size up to 400!
print("\n=== 3. DIRECT SEARCH FOR ANY JOIN-SEMILATTICE WITH R_self(L) < 0.43 ===")
# Try: poset = k-level poset / tree-like poset / Young lattice with a *TAIL* (chain below Grid m x m)!
# Wait: earlier we did Chain below Cube! What about Chain C_L below Grid m x m?!
def R_self_from_join_table(J):
    N = J.shape[0]
    H = math.log2(N)
    tot = 0.0
    for b in range(N):
        _, cnts = np.unique(J[:, b], return_counts=True)
        ps = cnts / N
        tot += -float(np.sum(ps * np.log2(ps)))
    return 1.0 - (tot / N) / H

# Build Grid 4x4 (N=70) and put Chain C_L below it (or above it)!
m = 4
paths = []
def gen4(idx, prev, cur):
    if idx == m: paths.append(tuple(cur)); return
    for v in range(prev, m + 1):
        cur.append(v); gen4(idx + 1, v, cur); cur.pop()
gen4(0, 0, [])
G = len(paths)
p_to_id = {p: i for i, p in enumerate(paths)}
JG = np.zeros((G, G), dtype=np.int32)
for i, a in enumerate(paths):
    for j, b in enumerate(paths):
        JG[i, j] = p_to_id[tuple(max(x, y) for x, y in zip(a, b))]

min_cg = 9.0; wit_cg = None
for L_below in [0, 5, 10, 20, 40, 70, 120]:
    for L_above in [0, 5, 10, 20]:
        N = L_below + G + L_above
        J = np.zeros((N, N), dtype=np.int32)
        for a in range(N):
            for b in range(N):
                if a < L_below and b < L_below: J[a, b] = max(a, b)
                elif a < L_below: J[a, b] = b
                elif b < L_below: J[a, b] = a
                elif a >= L_below + G and b >= L_below + G: J[a, b] = max(a, b)
                elif a >= L_below + G: J[a, b] = a
                elif b >= L_below + G: J[a, b] = b
                else: J[a, b] = L_below + JG[a - L_below, b - L_below]
        r = R_self_from_join_table(J)
        if r < min_cg: min_cg = r; wit_cg = (L_below, L_above, N, r)
print(f"  Chain C_Lb < Grid(4x4) < Chain C_La: MIN R_self = {min_cg:.6f} | wit={wit_cg}")
