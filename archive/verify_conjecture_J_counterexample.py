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

def check_in_J(mu, n):
    """Exact verification of (A) and (B) at EVERY active node of mu."""
    # Recursive check
    if n == 0:
        return True, 0.0
    h = 1 << (n - 1)
    m0 = mu[:h].sum(); m1 = mu[h:].sum()
    max_v = -1e9
    if m0 > 1e-15 and m1 > 1e-15:
        mu0 = mu[:h] / m0; mu1 = mu[h:] / m1
        c = C_pair_np(mu0, mu1, n - 1)
        h0 = H_np(mu0); h1 = H_np(mu1)
        vA = c - h1
        vB = c - h0 - math.log2(m1 / m0)
        max_v = max(vA, vB)
        ok0, mv0 = check_in_J(mu0, n - 1)
        ok1, mv1 = check_in_J(mu1, n - 1)
        return (ok0 and ok1 and max_v <= 1e-12), max(max_v, mv0, mv1)
    elif m0 > 1e-15:
        return check_in_J(mu[:h] / m0, n - 1)
    else:
        return check_in_J(mu[h:] / m1, n - 1)

def make_unif(elems):
    v = np.zeros(8)
    for x in elems: v[x] = 1.0 / len(elems)
    return v

X = make_unif([0, 1, 5]) # {000, 001, 101}
Y = make_unif([4, 5, 7]) # {100, 101, 111}
Z = make_unif([0, 2, 7]) # {000, 010, 111}

for name, D in [('X', X), ('Y', Y), ('Z', Z)]:
    ok, mv = check_in_J(D, 3)
    p = [sum(D[u] for u in range(8) if (u >> (2-j)) & 1) for j in range(3)]
    print(f"{name}: in_J={ok} (max_v={mv:.6f}), H={H_np(D):.6f}, p={np.round(p, 6)}")

C_XY = C_pair_np(X, Y, 3)
C_XZ = C_pair_np(X, Z, 3)
C_YZ = C_pair_np(Y, Z, 3)
print(f"\nC(X,Y) = {C_XY:.8f} vs log2(3) = {math.log2(3):.8f} (diff = {C_XY - math.log2(3):.8f})")
print(f"C(X,Z) = {C_XZ:.8f} vs log2(3) = {math.log2(3):.8f} (diff = {C_XZ - math.log2(3):.8f})")
print(f"C(Y,Z) = {C_YZ:.8f} vs log2(3) = {math.log2(3):.8f} (diff = {C_YZ - math.log2(3):.8f})")

# Now test the EXACT finite-K distribution:
# mu = (1 - p1) * delta_00 \otimes Z^{\otimes K}
#      + p1 * ((1 - q1) * delta_10 \otimes X^{\otimes K} + q1 * delta_11 \otimes Y^{\otimes K})
q1 = 0.60
p1 = 0.40
for K in [10, 50, 100, 200]:
    # Node u=1: mu_{10} = X^K, mu_{11} = Y^K, q = q1
    vA_u1 = K * (C_XY - H_np(Y))
    vB_u1 = K * (C_XY - H_np(X)) - math.log2(q1 / (1.0 - q1))
    # Root: mu_0 = delta_0 \otimes Z^K, mu_1 = (1-q1) delta_0 \otimes X^K + q1 delta_1 \otimes Y^K
    # C(mu_0, mu_1) = h(q1) + (1-q1)*K*C(Z,X) + q1*K*C(Z,Y)
    C_root = h2(q1) + K * ((1.0 - q1) * C_XZ + q1 * C_YZ)
    H_0 = K * H_np(Z)
    H_1 = h2(q1) + K * ((1.0 - q1) * H_np(X) + q1 * H_np(Y))
    vA_root = C_root - H_1
    vB_root = C_root - H_0 - math.log2(p1 / (1.0 - p1))
    # Marginals:
    p_bit1 = p1
    p_bit2 = p1 * q1
    p_X = np.array([1/3, 0.0, 2/3])
    p_Y = np.array([1.0, 1/3, 2/3])
    p_Z = np.array([1/3, 2/3, 1/3])
    p_leaf = (1.0 - p1) * p_Z + p1 * ((1.0 - q1) * p_X + q1 * p_Y)
    max_p = max(p_bit1, p_bit2, float(p_leaf.max()))
    print(f"K={K:3d} (n={2+3*K:3d}): vA_u1={vA_u1:+.5f}, vB_u1={vB_u1:+.5f}, vA_root={vA_root:+.5f}, vB_root={vB_root:+.5f} | max_p={max_p:.6f} | p_leaf={np.round(p_leaf, 5)}")

# Also check if we can optimize (p1, q1) and K to see the SMALLEST max_p and SMALLEST n!!
print("\nOptimizing (p1, q1) for this exact triple (X, Y, Z):")
best_mp = 9.0; best_pq = None
for q1 in np.linspace(0.585, 0.95, 500):
    slope = (1.0 - q1) * (C_XZ - math.log2(3)) + q1 * (C_YZ - math.log2(3))
    if slope >= -1e-9: continue
    for p1 in np.linspace(0.01, 0.50, 500):
        p_leaf = (1.0 - p1) * np.array([1/3, 2/3, 1/3]) + p1 * ((1.0 - q1) * np.array([1/3, 0.0, 2/3]) + q1 * np.array([1.0, 1/3, 2/3]))
        mp = max(p1, p1 * q1, float(p_leaf.max()))
        if mp < best_mp:
            best_mp = mp; best_pq = (p1, q1, slope, p_leaf)
p1, q1, slope, pl = best_pq
K_min = math.ceil((h2(q1) - math.log2(p1 / (1.0 - p1))) / (-slope))
print(f"  MIN max_p = {best_mp:.6f} at p1={p1:.4f}, q1={q1:.4f}, p2={p1*q1:.4f}, p_leaf={np.round(pl,5)}, slope={slope:.6f}, K_min={K_min} (n={2+3*K_min})")

# Also check smallest n where max_p < 0.5!
best_K = 10**9; best_small = None
for q1 in np.linspace(0.59, 0.99, 400):
    slope = (1.0 - q1) * (C_XZ - math.log2(3)) + q1 * (C_YZ - math.log2(3))
    if slope >= -1e-9: continue
    for p1 in np.linspace(0.05, 0.499, 400):
        p_leaf = (1.0 - p1) * np.array([1/3, 2/3, 1/3]) + p1 * ((1.0 - q1) * np.array([1/3, 0.0, 2/3]) + q1 * np.array([1.0, 1/3, 2/3]))
        mp = max(p1, p1 * q1, float(p_leaf.max()))
        if mp < 0.499:
            K_req = math.ceil(max(0.0, (h2(q1) - math.log2(p1 / (1.0 - p1)))) / (-slope))
            if K_req < best_K:
                best_K = K_req; best_small = (K_req, 2 + 3*K_req, p1, q1, mp, p_leaf)
if best_small:
    K_req, n_req, p1, q1, mp, pl = best_small
    print(f"  SMALLEST n with max_p < 0.499: K={K_req}, n={n_req} | p1={p1:.4f}, q1={q1:.4f}, max_p={mp:.6f}, p_leaf={np.round(pl,5)}")
