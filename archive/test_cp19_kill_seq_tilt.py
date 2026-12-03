import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def CE(q, x):
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    t1 = np.where(q <= 1e-15, 0.0, -q * np.log2(xc))
    t2 = np.where(1.0 - q <= 1e-15, 0.0, -(1.0 - q) * np.log2(1.0 - xc))
    return t1 + t2

# Test the K-bit INVERTED-SELECTOR adversary E_inv(K, x):
#   Bits 1..K: i.i.d. Bern(x) (so p = x <= 0.383!).
#   If A_1 = ... = A_K = 0 (prob q = (1-x)^K): all n body bits = 1!
#   Else (prob 1 - q): all n body bits ~ i.i.d. Bern(x)!
#   Marginal of body bits: p_body = q + (1 - q) * x = 1 - (1 - (1-x)^K)*(1 - x).
#   Under ANY FIXED sequential tilt f(x) = q_f (applied to BOTH selector bits AND body bits!):
#     Prob(A_1=...=A_K=0 under P_f) = (1 - q_f)^K!
#     Body condition: (1 - (1 - q_f)^K) * h(2 q_f - q_f^2) <= CE(q_f, x)  for ALL q_f in (0, 1)!
#   CHECK: For each K = 1..20, what is the SMALLEST p_body achievable by E_inv(K, x)
#   that satisfies (1 - (1 - q_f)^K) * h(2 q_f - q_f^2) <= CE(q_f, x) for ALL q_f in (0, 1)?!
qfs = np.linspace(1e-4, 0.9999, 2000)
h2q = h(2*qfs - qfs*qfs)
xs = np.linspace(0.05, 0.50, 2000)

print("=== K-BIT INVERTED-SELECTOR ADVERSARY E_inv(K, x) vs ALL FIXED f(x) ===")
best_overall = 1.0
for K in range(1, 25):
    # For each x, check if max_{q_f} [ (1 - (1-q_f)^K)*h(2 q_f - q_f^2) - CE(q_f, x) ] <= 0
    fac = (1.0 - (1.0 - qfs)**K) * h2q  # (2000,)
    # Check each x
    feas_p = 1.0; feas_x = 0.0; feas_q = 0.0
    for x in xs:
        ce = CE(qfs, x)
        if np.max(fac - ce) <= 1e-12:
            q = (1.0 - x)**K
            p = 1.0 - (1.0 - q)*(1.0 - x)
            if p < feas_p:
                feas_p = p; feas_x = x; feas_q = q
    if feas_p < best_overall:
        best_overall = feas_p
    if K <= 12 or K in (15, 20, 24):
        print(f"  K={K:2d}: min p_body = {feas_p:.9f} (at x={feas_x:.5f}, q={feas_q:.5f})")

# NOW ALSO CHECK WITH **mix(theta)** INCLUDED ON P_f!!
# Under P_f + mix(theta) (for ANY th in [0, 1) and ANY q_f in (0, 1)):
#   On K selector bits: P(A_i=0, B_i=0) = (1-q_f) * [th + (1-th)*(1-q_f)] = (1-q_f)*(1 - (1-th)*q_f)
#   So P(both in all-1 branch) = [(1-q_f)*(1 - (1-th)*q_f)]^K
#   P(A in all-1) = P(B in all-1) = (1-q_f)^K
#   So P(NEITHER in all-1 branch) = 1 - 2*(1-q_f)^K + [(1-q_f)*(1 - (1-th)*q_f)]^K !
#   Body condition: P(neither in all-1) * h(r_th(q_f, q_f)) <= (1 - (1-q_f)^K) * CE(q_f, x) !!
print("\n=== SAME E_inv(K, x) WITH BOTH P_f AND mix(theta) ===")
ths = [0.0, 0.05, 0.10604564, 0.25, 0.50, 0.80, 0.95]
for K in [4, 5, 6, 7, 8, 10]:
    # Precompute LHS/(1 - (1-q_f)^K) for each th
    max_lhs_ratio = np.zeros_like(qfs)
    for th in ths:
        r = th * qfs + (1.0 - th) * (2*qfs - qfs*qfs)
        p_both0 = ((1.0 - qfs) * (1.0 - (1.0 - th)*qfs)) ** K
        p_one0 = (1.0 - qfs) ** K
        p_neither = 1.0 - 2.0 * p_one0 + p_both0
        lhs_ratio = (p_neither / np.maximum(1.0 - p_one0, 1e-15)) * h(r)
        max_lhs_ratio = np.maximum(max_lhs_ratio, lhs_ratio)
    feas_p = 1.0; feas_x = 0.0
    for x in xs:
        ce = CE(qfs, x)
        if np.max(max_lhs_ratio - ce) <= 1e-12:
            q = (1.0 - x)**K
            p = 1.0 - (1.0 - q)*(1.0 - x)
            if p < feas_p:
                feas_p = p; feas_x = x
    print(f"  K={K:2d} (with mix(th)): min p_body = {feas_p:.9f} (at x={feas_x:.5f})")
