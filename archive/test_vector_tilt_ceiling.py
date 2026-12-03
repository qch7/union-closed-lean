import math
import numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# ==============================================================================
# PART 1: Asymptotic K-component B-block product mixtures under:
#   (A) Scalar tilt beta in R
#   (B) Vector tilt theta in R^B
# Using BOTH G_cross (exact KL) and G_jensen (relaxed linear cost)!
#
# Wait: Be 100% CAREFUL about the M -> inf limit of:
#   mu0 = sum_{j=1}^K w_j prod_{m=1}^B Bern(q_{j,m})^{alpha_m * M}
# Under vector tilt theta = (theta_1, ..., theta_B) in R^B:
#   For each component j, per-M log partition function is:
#     psi_j(theta) = sum_m alpha_m * log2(1 - q_{j,m} + q_{j,m} * 2^{-theta_m}).
#   Let psi_max = max_j psi_j(theta).
#   As M -> inf, ONLY components j with psi_j(theta) == psi_max survive!
#   Wait: if we tilt by theta + delta/M (tiny O(1/M) perturbation!), we can STILL select
#   ANY component j* that maximizes psi_j(theta) (even if tied!) OR any convex combination of tied ones!
#   In fact, for ANY component j* that is a strict maximizer of psi_j(theta):
#     - nu = mu_{-theta} concentrates 100% on component j* with tilted probs:
#         q'_{j*,m} = (q_{j*,m} * 2^{-theta_m}) / (1 - q_{j*,m} + q_{j*,m} * 2^{-theta_m})
#     - (1/M) H_lb^ind(nu) = sum_m alpha_m * h(2*q'_{j*,m} - (q'_{j*,m})^2)
#     - (1/M) H(nu)        = sum_m alpha_m * h(q'_{j*,m})
#     - (1/M) D_KL(nu||mu0) = -psi_{j*}(theta) - sum_m alpha_m * theta_m * q'_{j*,m}
#                           = sum_m alpha_m * D_KL(q'_{j*,m} || q_{j*,m}) !
#       WAIT A SECOND!! CHECK THAT!
#       Is (1/M) E_nu[-log2 mu0(X)] REALLY sum_m alpha_m * H_cross(q'_{j*,m}, q_{j*,m})?!
#       CHECK! For a typical x from comp j* (tilted to q'):
#         mu0(x) >= w_{j*} * prod_m q_{j*,m}^{n_{1,m}} (1 - q_{j*,m})^{n_{0,m}}
#         Wait: COULD another component j != j* assign LARGER probability to typical x of (j*, q')?!
#         YES!! -log2 mu0(x) = -log2(sum_j w_j P_j(x)) -> min_j [sum_m alpha_m * H_cross(q'_{j*,m}, q_{j,m})] !!
#       WHOA!! WHAT A CATCH!!
#       Let's verify: if x has empirical frequencies q'_m on block m, then
#         -(1/M) log2 P_j(x) = sum_m alpha_m * H_cross(q'_m, q_{j,m}) !
#       So -(1/M) log2 mu0(x) = min_j sum_m alpha_m * H_cross(q'_m, q_{j,m}) <= sum_m alpha_m * H_cross(q'_m, q_{j*,m})!
#       Since the RHS is SMALLER (easier to contradict!), using sum_m alpha_m * H_cross(q'_m, q_{j*,m}) is CONSERVATIVE (safe upper bound on E[-log2 mu0])!
#       Wait: what about D_KL(nu || mu0) = -psi_max(theta) - sum_m alpha_m theta_m q'_m?
#       CHECK: For TRUE mu_{-theta}(x) = mu0(x) 2^{-<theta,x>} / Z:
#         D_KL(mu_{-theta} || mu0) = -<theta, E_nu[x]> - log2 Z(theta)  (EXACT!)
#       And (1/M) log2 Z(theta) = max_j psi_j(theta) = psi_{j*}(theta)  (EXACT!)
#       WAIT: Then H(nu) + D_KL(nu || mu0) = sum_m alpha_m h(q'_m) - psi_{j*}(theta) - sum_m alpha_m theta_m q'_m
#                                          = sum_m alpha_m H_cross(q'_m, q_{j*,m})!
#       Why did those match? Because at the maximizer j* of psi_j(theta), the tilted x REALLY IS dominated by comp j*!
#       Proof: For any j, H_cross(q', q_j) + <theta, q'> - h(q') = D_KL(q' || q_{j, tilted}) - psi_j(theta) >= -psi_j(theta) >= -psi_{j*}(theta) = H_cross(q', q_{j*}) + <theta, q'> - h(q')!
#       BOOM!! EXACT EQUALITY!!
#
#   NOW TEST: Does EVERY K-component B-block mixture with max_m E[q_m] <= c have SOME theta in R^B
#   (or scalar beta in R) such that G_cross(theta) > 0 (or G_jensen(theta) > 0)?!
# ==============================================================================

print("=== PART 1: EXACT Test of G_cross & G_jensen on K-component B-block mixtures (M -> inf) ===", flush=True)
# Note: For a SINGLE component j* selected by theta:
#   G_cross(j*, theta) = sum_m alpha_m * [h(2 q'_m - q'_m^2) - H_cross(q'_m, q_{j*,m})]
#   Wait: if we optimize over ALL theta in R^B, which components j* can be selected?
#   ANY component j* such that there exists theta with psi_{j*}(theta) > psi_j(theta) for all j != j*!
#   WAIT A SECOND!!
#   HOLD EVERYTHING!! STOP AND CHECK A 2-COMPONENT 1-BLOCK MIXTURE:
#     mu0 = (1-lam) * Bern(q)^M + lam * delta_1^M  (MOFFAT!!)
#   For ANY theta > 0:
#     psi_0(theta) = log2(1 - q + q 2^{-theta})
#     psi_1(theta) = -theta
#     Since 1 - q + q 2^{-theta} > 2^{-theta} for q < 1, psi_0(theta) > psi_1(theta) FOR EVERY theta > 0!!
#   So ANY theta > 0 selects comp 0 (Bern(q)^M) and gives G_cross = h(2q'-q'^2) - H_cross(q', q) > 0!
#
#   NOW CHECK A HARDER 2-COMPONENT 1-BLOCK MIXTURE:
#     mu0 = w1 * Bern(q1)^M + w2 * Bern(q2)^M  with  w1*q1 + w2*q2 <= c!
#   Suppose q1 < q2 (so q1 < c < 1/2!).
#   For theta > 0 (ANY theta > 0!):
#     psi_1(theta) = log2(1 - q1 + q1 2^{-theta}) > log2(1 - q2 + q2 2^{-theta}) = psi_2(theta)!!
#   So ANY theta > 0 selects the SMALLER-density component q1 < c < 1/2!!
#   And for q1 < 1/2, we ALREADY PROVED sup_{theta > 0} [h(2q'-q'^2) - H_cross(q', q1)] > 0!!
#   WHAT?! THAT MEANS EVERY 1-BLOCK MIXTURE sum_j w_j Bern(q_j)^M IS COMPLETELY SOLVED UP TO c = 0.500000!!
#
#   WAIT A SECOND!! WHAT ABOUT A B-BLOCK MIXTURE (B >= 2) WHERE NO SINGLE COMPONENT HAS q_{j,m} < 0.5 ON *ALL* BLOCKS?!
#   E.g. B = 2, K = 2:
#     Comp 1 (weight 0.5): Bern(0.76)^M x Bern(0.00)^M  (avg = 0.38!)
#     Comp 2 (weight 0.5): Bern(0.00)^M x Bern(0.76)^M  (avg = 0.38!)
#   CHECK THAT RIGHT NOW!!
#     On Comp 1: block 1 has q = 0.76 > 0.5, block 2 has q = 0.00!
#     Marginal on block 1 = 0.38, marginal on block 2 = 0.38!!
#     WHAT HAPPENS TO G_cross ON COMP 1 FOR *EVERY* theta = (theta_1, theta_2)?!
#     Block 2 is Bern(0) -> H(union) = 0, H_cross = 0!
#     Block 1 is Bern(0.76) -> h(2q' - q'^2) - H_cross(q', 0.76):
#       Let's check if sup_{q'} [h(2q'-q'^2) - H_cross(q', 0.76)] is POSITIVE OR NEGATIVE!!

for q in [0.45, 0.50, 0.55, 0.60, 0.70, 0.76, 0.85]:
    qs = np.linspace(1e-5, 1.0 - 1e-5, 2000)
    vals = [h_bin(2*qp - qp*qp) - (-qp*math.log2(q) - (1-qp)*math.log2(1-q)) for qp in qs]
    mx = max(vals)
    qbest = qs[int(np.argmax(vals))]
    print(f"  Single Bern(q={q:.2f}): sup_q' [h(2q'-q'^2) - H_cross(q', q)] = {mx:+.6f} at q'={qbest:.4f}", flush=True)

print("\n=== CHECK THE 2-BLOCK SYMMETRIC COMP COUNTEREXAMPLE: 0.5*(Bern(0.76)^M x 0^M) + 0.5*(0^M x Bern(0.76)^M) ===", flush=True)
# WAIT A SECOND!!
# In Comp 1 = Bern(0.76)^M x 0^M, Comp 2 = 0^M x Bern(0.76)^M:
# If theta = (beta, beta) (SYMMETRIC scalar tilt!), THEN psi_1(theta) == psi_2(theta) (EXACT TIE!!)!
# So mu_{-beta} KEEPS BOTH COMPONENTS WITH WEIGHT 0.5 EACH!!
# Let's compute G_cross(beta, beta) AND G_jensen(beta, beta) when BOTH components survive (weight 0.5 each)!!
for q in [0.60, 0.70, 0.76, 0.80, 0.90, 0.96, 0.99]:
    p_marg = 0.5 * q
    best_c = -1e9; bc = 0.0
    best_j = -1e9; bj = 0.0
    for b in np.linspace(-2.0, 4.0, 601):
        qp = (q * 2.0**(-b)) / (1.0 - q + q * 2.0**(-b))
        # On EACH block (half of coords):
        #   0.5 prob comp has Bern(qp), 0.5 prob comp has Bern(0).
        #   In A u B (independent!):
        #     (1,1) prob 0.25 -> Bern(2qp - qp^2) on block 1, Bern(0) on block 2
        #     (2,2) prob 0.25 -> Bern(0) on block 1, Bern(2qp - qp^2) on block 2
        #     (1,2) + (2,1) prob 0.50 -> Bern(qp) on block 1, Bern(qp) on block 2!
        #   Per-M (total across BOTH blocks, divided by 2M):
        #     H(A u B)/(2M) = 0.25 * h(2qp - qp^2) + 0.50 * h(qp)
        #     H(nu)/(2M)    = 0.50 * h(qp)
        #     H_cross/(2M)  = 0.50 * (-qp*log2(q) - (1-qp)*log2(1-q))
        #     E_0/(2M)      = 0.50 * q
        #     E_nu/(2M)     = 0.50 * qp
        H_u = 0.25 * h_bin(2*qp - qp*qp) + 0.50 * h_bin(qp)
        H_nu = 0.50 * h_bin(qp)
        H_cr = 0.50 * (-qp * math.log2(q) - (1.0 - qp) * math.log2(1.0 - q))
        g_c = H_u - H_cr
        g_j = H_u - H_nu - b * 0.50 * (q - qp)
        if g_c > best_c: best_c, bc = g_c, b
        if g_j > best_j: best_j, bj = g_j, b
    print(f"  2-block sym q={q:.2f} (marg p={p_marg:.3f}): max G_cross={best_c:+.6f} (b={bc:.2f}) | max G_jensen={best_j:+.6f} (b={bj:.2f})", flush=True)
