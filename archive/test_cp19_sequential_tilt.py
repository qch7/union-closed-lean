import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def CE(q, x):
    # Cross-entropy -q log2(x) - (1-q) log2(1-x), defined when q=0 if x=0 and q=1 if x=1
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    t1 = np.where(q <= 1e-15, 0.0, -q * np.log2(xc))
    t2 = np.where(1.0 - q <= 1e-15, 0.0, -(1.0 - q) * np.log2(1.0 - xc))
    return t1 + t2

# ==============================================================================
# TEST 1: SEQUENTIAL TILTING P_f (A_i ~ Bern(f(X_i)) | A_{<i})!
#   First check the 1D function:
#     rho_f(x) := max_{q in [0, 1]} [ h(2q - q^2) / CE(q, x) ]  for x in (0, 1)!
#   Wait: if A, B ~ P_f are i.i.d. on a SINGLE-VALUE distribution X = x (i.e. Cube-like):
#     H(A U B) / H(U) = h(2q - q^2) / CE(q, x) <= 1!
#   Check where max_q h(2q - q^2) / CE(q, x) > 1!!
# ==============================================================================
print("=== TEST 1: Exact 1D gain of Sequential Tilting P_f on constant X = x ===")
qs = np.linspace(1e-4, 0.9999, 2000)
h2q = h(2*qs - qs*qs)
for x in [0.20, 0.29289, 0.35, 0.382, 0.40, 0.45, 0.49, 0.50, 0.51]:
    ce = CE(qs, x)
    ratios = h2q / ce
    i = np.argmax(ratios)
    print(f"  x = {x:.5f}: max_q [h(2q-q^2) / CE(q,x)] = {ratios[i]:.7f} at q* = {qs[i]:.5f} (vs plain h(2x-x^2)/h(x) = {h(2*x-x*x)/h(x):.7f})")

# ==============================================================================
# TEST 2: WHAT ABOUT *ASYMMETRIC* A ~ U, B ~ P_f (WITH f(x) = x^gamma OR OPTIMAL f)?!
#   WAIT A SECOND!!
#   For A ~ U (exact marginal p_i!) and B ~ P_f (independent of A!):
#     H(A U B) <= H(U) = sum_i E_U[h(X_i)]!
#   NO KL COST AT ALL ON THE RHS — IT IS LITERALLY H(U) = E_U[h(X_i)]!!
#   AND ON THE LHS:
#     H(A U B) >= sum_i E_{X_i ~ mu_U, Y_i ~ mu_{P_f}}[ h(X_i + f(Y_i) - X_i f(Y_i)) ] !!
#   WAIT A SECOND!! CHECK WHAT HAPPENS ON THE *2-POINT* ADVERSARY F_sym(M, K, x*)!!
#     On F_sym(8, K, 0.2965):
#       - Under U: each of 8 blocks has prob 1/8 of all-1, 7/8 of Bern(0.2965).
#       - Under P_f (with f(x) < x slightly): Blocks 1..7 have prob 0 of all-1, Block 8 has prob 1 of all-1!
#       - NOW COMPUTE H(A U B) FOR A ~ U, B ~ P_f!!
#         * Blocks 1..7: A is Bern(0.2965) w.p. 7/8; B is Bern(f(0.2965)) w.p. 1.000!
#           Contribution of Blocks 1..7: 7 * (7/8) * K * h(x* + f(x*) - x* f(x*))!
#         * Block 8: B is ALL-1 w.p. 1.000 => contribution = 0!
#         * Wait: 7 * (7/8) = 49/8 = 6.125 K vs H(U) = 7 * 0.877 K = 6.139 K!
#           (Even with h = 1.000, 6.125 < 6.139! Because B killed Block 8!)
#     NOW COMPARE WITH **BOTH** A, B ~ P_f!!
#       - Under BOTH A, B ~ P_f:
#         * Blocks 1..7: BOTH A and B are Bern(f(0.2965)) w.p. 1.000!
#           Contribution: 7 * K * h(2 f(x*) - f(x*)^2) = 7.000 K!
#         * Block 8: ALL-1 => 0!
#         * RHS = H(U) = 6.139 K!
#         * **7.000 K >> 6.139 K (VIOLATED BY +14.0%!!)**
#
#   NOW TEST: CAN *ANY* k-BIT DISTRIBUTION P ON {0,1}^k (k=3, 4) SURVIVE
#   H(A_f U B_f) <= H(U) FOR ALL SEQUENTIAL TILTS f(x) = x^gamma (gamma in [0.5, 4.0])
#   WITH p_max < 0.50 (OR < 0.383175)?!
#   WAIT A SECOND!! STOP EVERYTHING!!
#   TEST THIS ON REAL UC FAMILIES FIRST (SO WE KNOW IT NEVER VIOLATES REAL UC FAMILIES!)
#   AND THEN OPTIMIZE AN ADVERSARIAL NON-UC DISTRIBUTION TO MINIMIZE p_max SUBJECT TO
#   H(A_f U B_f) <= H(U) FOR ALL gamma!!
# ==============================================================================
print("\n=== TEST 2: Sanity check on REAL UC families (must NEVER violate H(A_f U B_f) <= H(U)!) ===")
def eval_seq_tilt_exact(P, k, gammas=(1.0, 1.5, 2.0, 3.0, 0.5)):
    """For a distribution P (uniform on F, or general P on {0,1}^k),
    compute P_f for f(x) = x^gamma along perm (0,1,...,k-1), and compute exact H(A_f U B_f)
    (AND chain-rule lower bound E_{P_f x P_f}[h(f(X)+f(Y)-f(X)f(Y))]) vs H_U_upper = sum E_{P_f}[CE(f(X), X)]!
    Note: for uniform U on F, sum E_{P_f}[CE(f(X), X)] == log2(|F|) == H(U) IDENTICALLY!
    For a general non-uniform U, sum E_{P_f}[CE(f(X), X)] == H(P_f) + KL(P_f || U)!
    Wait: for non-uniform U, is H(A_f U B_f) <= H(P_f) + KL(P_f || U)?
    YES, IF U = Unif(F), because H(P_f) + KL(P_f || U) = log2 |F|!
    """
    N = 1 << k
    # Compute exact conditional probabilities X_i(prefix) under P along (0, 1, ..., k-1)
    # Prefix of length i is (x & ((1<<i) - 1))
    X_cond = np.zeros((k, N), dtype=np.float64)
    for i in range(k):
        mask = (1 << i) - 1
        bit = 1 << i
        # Group by (x & mask)
        for pref in range(1 << i):
            idx = [x for x in range(N) if (x & mask) == pref]
            w = sum(P[x] for x in idx)
            if w > 1e-15:
                w1 = sum(P[x] for x in idx if (x & bit))
                p1 = w1 / w
                for x in idx:
                    X_cond[i, x] = p1
    results = []
    for gam in gammas:
        # Compute P_f(x) = prod_{i=0}^{k-1} [ f(X_i) if bit_i=1 else 1-f(X_i) ]
        # and chain-rule LHS and RHS!
        Pf = np.ones(N, dtype=np.float64)
        for i in range(k):
            fx = X_cond[i] ** gam
            bit_i = (np.arange(N) >> i) & 1
            Pf *= np.where(bit_i == 1, fx, 1.0 - fx)
        # RHS = sum_i E_{Pf}[ CE(f(X_i), X_i) ]
        rhs = 0.0
        lhs_cr = 0.0
        for i in range(k):
            fx = X_cond[i] ** gam
            rhs += float(np.dot(Pf, CE(fx, X_cond[i])))
            # Chain-rule LHS: E_{A, B ~ Pf}[ h(f(X_i(A)) + f(X_i(B)) - f(X_i(A)) f(X_i(B))) ]
            # Wait: exact pairwise matrix!
            S = fx[:, None] + fx[None, :] - fx[:, None] * fx[None, :]
            lhs_cr += float(Pf @ h(S) @ Pf)
        # Also exact H(A_f U B_f):
        P_or = np.zeros(N, dtype=np.float64)
        for a in range(N):
            if Pf[a] <= 1e-15: continue
            for b in range(N):
                if Pf[b] <= 1e-15: continue
                P_or[a | b] += Pf[a] * Pf[b]
        H_or = float(-np.sum(P_or[P_or > 1e-15] * np.log2(P_or[P_or > 1e-15])))
        results.append((gam, lhs_cr, H_or, rhs))
    return results

# Test on Cube(4), Chain(4), M3 (n=3), and FamA(4, 2)
for name, k, F in [
    ("Cube(4)", 4, list(range(16))),
    ("Chain(4)", 4, [0, 1, 3, 7, 15]),
    ("Chain(4)_rev", 4, [0, 8, 12, 14, 15]),
    ("M3", 3, [0, 1, 2, 4, 7]),
]:
    N = 1 << k
    P = np.zeros(N); P[F] = 1.0 / len(F)
    res = eval_seq_tilt_exact(P, k, gammas=(1.0, 1.5, 2.0, 3.0))
    print(f"  {name:14s} (log2|F|={np.log2(len(F)):.4f}):")
    for gam, cr, hor, rhs in res:
        print(f"    gam={gam:.1f}: cr={cr:.4f} <= H_or={hor:.4f} <= rhs={rhs:.4f}  (gap rhs-cr = {rhs-cr:+.4f})")

# ==============================================================================
# TEST 3: NOW TRY TO *KILL* SEQUENTIAL TILTING!
#   Can ANY k-bit distribution P (k=3, 4) satisfy:
#     lhs_cr(gamma) <= rhs(gamma)  for ALL gamma in (0.5, 0.8, 1.0, 1.3, 1.7, 2.5, 4.0)
#   AND HAVE p_max < 0.50 (WAIT: WHAT IS THE MINIMUM p_max OF SEQUENTIAL TILTING)?!
# ==============================================================================
print("\n=== TEST 3: Minimum p_max of general k-bit distribution under Sequential Tilting P_f! ===")
for k in [2, 3, 4]:
    N = 1 << k
    bits = np.array([[(x >> j) & 1 for j in range(k)] for x in range(N)], dtype=np.float64)
    gammas = (0.7, 1.0, 1.3, 1.7, 2.2, 3.0, 5.0)
    rng = np.random.default_rng(100 + k)
    best_p = 1.0; best_P = None
    for r in range(10):
        z0 = rng.normal(0.0, 1.5, size=N)
        def loss(z):
            zz = z - np.max(z)
            P = np.exp(zz); P /= np.sum(P)
            H = float(-np.sum(P * np.log2(np.maximum(P, 1e-30))))
            pmax = float(np.max(P @ bits))
            viol = max(0.0, 0.2 - H)
            for gam, cr, hor, rhs in eval_seq_tilt_exact(P, k, gammas):
                if cr > rhs:
                    viol += (cr - rhs)
            return pmax + 300.0 * viol + 30000.0 * viol * viol
        res = minimize(loss, z0, method='Powell', options={'maxiter': 150, 'ftol': 1e-8})
        zz = res.x - np.max(res.x); P = np.exp(zz); P /= np.sum(P)
        H = float(-np.sum(P * np.log2(np.maximum(P, 1e-30))))
        pmax = float(np.max(P @ bits))
        viol = max(0.0, 0.2 - H) + sum(max(0.0, cr - rhs) for _, cr, _, rhs in eval_seq_tilt_exact(P, k, gammas))
        if viol < 1e-6 and pmax < best_p:
            best_p = pmax; best_P = P
    print(f"  k={k}: min p_max (chain-rule seq tilt ONLY, 1 perm!) = {best_p:.7f}")
    if best_P is not None:
        print(f"       p_vec = {np.round(best_P @ bits, 4)}, P[:8] = {np.round(best_P[:8], 4)}")
