import math, numpy as np
from scipy.optimize import minimize

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== 1. Testing alpha-synchronized union on Bern(p)^N x (3-layer_m)^K! ===")
# On Bern(p)^N:
#   H(A)/N = h(p)
#   H(C^(alpha))/N = h(p + (1 - alpha)*p*(1 - p))
#   Gain_B(alpha, p) = h(p + (1 - alpha)*p*(1 - p)) - h(p)
#
# On a 3-layer_m block with spike prob (1 - eps) at 0, cloud prob eps uniformly on the m sets of size m-1 (marginal p = eps*(m-1)/m -> eps):
#   H(A) = h(eps) + eps * log2(m) ~ eps * log2(m)  (as m -> inf)
#   Under alpha-sync (each of m coords in S w.p. alpha):
#   - If A = 0 (prob 1 - eps): A_S = 0. For m -> inf, |S| ~ alpha*m -> inf (for ANY alpha > 0), so B = 0 w.p. 1 -> C = 0!
#   - Wait: what if alpha = 0 EXACTLY? Then B is independent of A:
#       A=0, B=0: prob (1-eps)^2 -> C = 0
#       A=0, B in cloud OR A in cloud, B=0: prob 2*eps*(1-eps) -> C in cloud (entropy log2 m)
#       A, B in cloud: prob eps^2 -> C = [m] (entropy 0)
#       So H(C^(0)) ~ 2*eps*(1 - eps) * log2(m) => Gain_3L(0, eps) / H(3L) = 2*(1-eps) - 1 = 1 - 2*eps!
#   - For ANY alpha > 0 (fixed as m -> inf):
#       A = 0 (prob 1 - eps): A_S = 0 => B = 0 => C = 0 (entropy 0).
#       A in cloud (prob eps): its unique 0-coordinate is in S w.p. alpha (then B = A => C = A, entropy log2 m),
#         and in S^c w.p. (1 - alpha) (then B is uniform over cloud elements with 0 in S^c, so C = [m] w.p. 1, entropy 0!).
#       WAIT A SECOND!!
#       So for ANY fixed alpha > 0:
#         H(C^(alpha)) ~ alpha * eps * log2(m)!!
#         Gain_3L(alpha, eps) / H(3L) = alpha - 1 < 0!!
#   - WHAT IF alpha = c / m (O(1/m)!!)?!
#     Then |S| ~ Poisson(c)!
#     If S = empty (prob e^{-c}): independent -> 2*eps*(1-eps)*log2(m)!
#     Wait: even if |S| = 1 (prob c e^{-c}): A = 0 => A_S = 0 (does NOT rule out cloud! Wait: a cloud element has A_S = 0 w.p. 1/m -> 0! So even |S| = 1 rules out cloud w.p. 1 - 1/m!!).
#     SO ONLY S = EMPTY (prob e^{-c}) GIVES THE INDEPENDENT TERM 2*eps*(1-eps),
#     AND S != EMPTY (prob 1 - e^{-c}) GIVES:
#       A in cloud -> its 0 is in S w.p. 0 (since |S| = O(1) << m), so C = [m] (entropy 0)!!
#     SO FOR alpha = c / m: H(C) ~ e^{-c} * 2*eps*(1-eps) * log2(m) < 2*eps*(1-eps) * log2(m)!!

# WAIT A SECOND!! CHECK A SINGLE SCALE PRODUCT: Bern(p)^N x (3-layer_m)^K!
# At alpha = 0:
#   Bern(p)^N loses: h(2p - p^2) - h(p) < 0 (for p > 0.381966)
#   3-layer_m gains: (1 - 2p) * H_3L > 0 (for p < 0.5)!
# At alpha > 0:
#   Bern(p)^N gains: h(p + (1-alpha)*p*(1-p)) - h(p) > 0!
#   3-layer_m loses: -(1 - alpha) * H_3L < 0!
# CHECK THE MINIMAX OVER RATIO r = H_3L / H_Bern OF max_alpha [ Gain_Bern(alpha) + r * Gain_3L(alpha) ]!!
# For a fixed p in (0.381966, 0.5):
#   At alpha = 0:      g0(r) = [h(2p - p^2) - h(p)] / h(p)  +  r * (1 - 2p)
#   At alpha in (0,1): ga(r) = [h(p + (1-a)*p*(1-p)) - h(p)] / h(p)  -  r * (1 - a)
#   Take max over alpha in (0, 1) of ga(r): as alpha -> 1^-, ga(r) ~ (1 - alpha) * [ p(1-p)log2((1-p)/p)/h(p) - r ]!!
#   HOLD EVERYTHING!! LOOK AT THE SLOPE AT alpha -> 1^-!!
#   IF r < r_crit1 := p(1-p)log2((1-p)/p) / h(p), THEN alpha -> 1^- IS STRICTLY POSITIVE!!
#   AND AT alpha = 0, g0(r) > 0 WHENEVER r > r_crit0 := [h(p) - h(2p - p^2)] / [h(p) * (1 - 2p)]!!
#   SO THERE IS A POSITIVE alpha FOR EVERY r >= 0  IFF  r_crit0 < r_crit1!!

print("Checking r_crit0 (from alpha=0) vs r_crit1 (from alpha->1^-) for p in (0.382, 0.50):")
for p in np.linspace(0.382, 0.495, 24):
    hp = h_bin(p)
    r_crit0 = (hp - h_bin(2*p - p*p)) / (hp * (1.0 - 2*p))
    # also max over alpha in (0, 1) of [h(p + (1-a)p(1-p)) - h(p)] / [h(p)*(1-a)]
    # By concavity of h, the secant slope [h(p + eps*p(1-p)) - h(p)] / eps is MAXIMIZED as eps -> 0^+ (i.e. alpha -> 1^-)!
    r_crit1 = (p * (1 - p) * math.log2((1 - p) / p)) / hp
    status = "PASSES!" if r_crit0 < r_crit1 else "FAILS!"
    print(f"  p={p:.5f}: r_crit0={r_crit0:.6f}, r_crit1={r_crit1:.6f}  => {status}")
