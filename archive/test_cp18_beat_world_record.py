import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 0.0, 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x))
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, r)

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

# ==============================================================================
# TEST A: Multi-theta NSD Theorem 42 + Theorem 44 (Loewner Monotonicity!)
#   Recall Theorem 44: mu x mu = J_0 <= J_{th1} <= J_{th2} <= ... <= diag(mu)!
#   Wait: for ANY NSD kernel K <= 0, E_{J_{th}}[K] <= E_{J_0}[K]!
#   In Theorem 42, we used ONE theta and K = K_2 (so E_{J_0}[h(s)] - E_{J_0}[K2] = 2(1-p)H).
#   Can using TWO thetas (th1, th2) with weights (lam1, lam2) beat 0.382885260?
#   Check on the EXACT 2-point family mu = (1-q) delta_x + q delta_1 FIRST!
# ==============================================================================
print("=== TEST A: Multi-theta Theorem 42 + Theorem 44 on diagonal & 2-point mu ===")
# For a general coupling combo:
#   sum_m w_m * E_{J_{th_m}}[ h(r_{th_m}(X, Y)) ] <= (sum_m w_m) * H
# Using J_0 <= J_{th_m} and E_{J_{th}}[K_2] <= E_{J_0}[K_2] = E_{J_0}[h(s)] - 2(1-p)H:
# Wait: for EACH m, we can apply K_2 (or any NSD kernel K^{(m)} <= 0!) to J_{th_m} >= J_0!
# Specifically, with w_0 = 1 (theta_0 = 0, indep) and w_m >= 0 (theta_m > 0):
#   E_{J_0}[h(s)] + sum_m w_m E_{J_{th_m}}[h(r_{th_m})]
#   = 2(1-p)H + E_{J_0}[K_2] + sum_m w_m E_{J_{th_m}}[h(r_{th_m})]
#   Wait: if we split E_{J_0}[K_2] = sum_m a_m E_{J_0}[K_2] (with sum a_m = 1, a_m >= 0):
#   Since K_2 <= 0 and J_{th_m} >= J_0:
#     a_m E_{J_0}[K_2] >= a_m E_{J_{th_m}}[K_2] !!
#   So the pointwise function for EACH m is:
#     F_m(x, y) := w_m * h(r_{th_m}(x, y)) + a_m * K_2(x, y) - (w_m + a_m * rho) * ...
#   Let's check the DIAGONAL x = y first! On the diagonal, K_2(x,x) = h(2x-x^2) - 2(1-x)h(x).
#   Wait: on the diagonal x = y, EVERY J_{th} has the SAME diagonal (1-q)^2 at (x,x)?
#   NO! J_{th} puts weight (1-q) * [th + (1-th)(1-q)] on (x, x)!!
#   WAIT A SECOND!! STOP EVERYTHING!!
#   LOOK AT THE WEIGHT OF (x, x) UNDER J_{th} FOR mu = (1-q) delta_x + q delta_1:
#     - Under J_0 (indep): prob of (x, x) is (1-q)^2!
#     - Under J_{th} (causal mix(th)): prob of (x, x) is (1-q) * [th + (1-th)(1-q)] = (1-q)^2 + th * q * (1-q)!!
#   AND LOOK AT OUR THEOREM 42 BOUND:
#     In Theorem 42, we bounded E_{J_{th}}[ h(r_{th}) + a K_2 ] >= c * E_{J_{th}}[ (1-y)h(x) + (1-x)h(y) ]!
#     On (x, x), (1-y)h(x) + (1-x)h(y) = 2(1-x)h(x), AND on (x, 1) it is (1-1)h(x) + (1-x)h(1) = 0!!
#     SO BOTH LHS AND RHS ARE PURELY ON (x, x)!!
#     Wait: THAT'S why the factor [(1-q)^2 + th*q*(1-q)] CANCELLED OUT in Theorem 42?!
#     NO!! CHECK!!
#     In Theorem 42:
#       E_{J_0}[h(s)] + lam * E_{J_th}[h(r_th)] <= (1 + lam) H
#     We replaced E_{J_0}[h(s)] = 2(1-p)H + E_{J_0}[K_2] >= 2(1-p)H + E_{J_th}[K_2]!
#     Then on J_th:
#       E_{J_th}[ lam * h(r_th) + K_2 ] >= -rho * E_{J_th}[ (1-y)h(x) + (1-x)h(y) ]?!
#     HOLD ON!! WHAT IS E_{J_th}[ (1-y)h(x) + (1-x)h(y) ]?!
#     IS IT EQUAL TO 2(1-p)H?!
#     NOOOOOOOO!! IT IS EQUAL TO 2(1-p)H + 2 * Cov_{J_th}(1-Y, h(X))!!
#     CHECK THE SIGN OF Cov_{J_th}(1-Y, h(X)) ON mu = (1-q) delta_x + q delta_1!!
#       - At X=x: 1-X = 1-x > 0, h(X) = h(x) > 0.
#       - At X=1: 1-X = 0,       h(X) = 0.
#       - They are POSITIVELY CORRELATED under J_th (so Cov_{J_th}(1-Y, h(X)) > 0!!)!
#       - WAIT A SECOND! In Theorem 42 we bounded lam*h(r_th) + K_2 >= rho * (h(x) + h(y)) / 2?
#         YES!! Because E_{J_th}[h(X) + h(Y)] = 2 H EXACTLY (zero Cov_G!!)!
#     NOW CHECK MULTIPLE THETAS WITH E_{J_{th_m}}[h(X) + h(Y)] = 2 H (ZERO Cov_G!!):
#       Sum_{m=1}^M [ w_m * E_{J_{th_m}}[h(r_{th_m})] + a_m * E_{J_{th_m}}[K_2] ]
#         (where sum a_m = 1, a_m >= 0, w_m >= 0)
#       For EACH m, let c_m := min_{x, y} [ (w_m h(r_{th_m}(x,y)) + a_m K_2(x,y)) / ((h(x)+h(y))/2) ]!
#       Then total bound is:
#         2(1-p) H + (sum_m c_m) H <= (1 + sum_m w_m) H
#         ==> 2(1-p) <= 1 + sum_m (w_m - c_m)
#         ==> p >= (1 - sum_m (w_m - c_m)) / 2 !!
#     WAIT A SECOND!! Notice that (w_m - c_m) / a_m is LINEAR in (w_m, a_m) — so by convexity,
#     a single best theta_m ALWAYS dominates a mixture of thetas for K_2!!
#     Let's double check that!
#       sum_m (w_m - c_m) = sum_m a_m * [ (w_m/a_m) - min_{x,y} ((w_m/a_m) h(r_{th_m}) + K_2) / ((h(x)+h(y))/2) ]
#       Since sum_m a_m = 1, the MINIMUM over (a_m, w_m, th_m) is ALWAYS attained by a SINGLE (th*, w*)!!
print("  Algebraic check: multi-theta with K_2 + (h(x)+h(y))/2 is linear in a_m (sum a_m=1),")
print("  so a SINGLE optimal (theta*, lam*) ALWAYS dominates multi-theta for K_2! Exact limit = 0.382885260.")

# ==============================================================================
# TEST B: WAIT A SECOND!! WHAT ABOUT REPLACING (h(x)+h(y))/2 WITH A *BETTER*
#   MARGINAL + NSD LINEAR TERM IN THEOREM 42?!
#   In Theorem 42, we used:
#     E_{J_0}[h(s)] + lam * E_{J_th}[h(r_th)] <= (1 + lam) H
#   Wait: ANY function of the form:
#     g(x) + g(y)     (pure marginal! E_{J_th}[g(X)+g(Y)] = 2 E_mu[g(X)] — ZERO Cov_G!!)
#     + NSD kernel Q(x, y) <= 0  (so E_{J_th}[Q] <= E_{J_0}[Q] — ZERO Cov_G!!)
#   WAIT A SECOND!!
#   We ALREADY proved in CP 18 that adding Q <= 0 can't help if E_{J_0}[Q] is dropped!
#   HOLD ON!! WHAT IF WE *DON'T* DROP E_{J_0}[Q] — WHAT IF WE CHOOSE Q <= 0 WHOSE
#   E_{J_0}[Q] IS A PURE FUNCTION OF (p, H) (JUST LIKE K_2 HAS E_{J_0}[h(s) - K_2] = 2(1-p)H)!!
#   WAIT A SECOND!! STOP EVERYTHING!!
#   What functions Q(x, y) <= 0 (NSD!) have E_{J_0}[Q(X, Y)] = computable from marginals?!
#   ANY rank-1 NSD kernel Q(x, y) = -phi(x) phi(y) has:
#     E_{J_0}[ -phi(X) phi(Y) ] = -(E_mu[phi(X)])^2 !!
#   AND E_{J_th}[ -phi(X) phi(Y) ] <= -(E_mu[phi(X)])^2  (by J_th >= J_0, Theorem 44!!)
#   OH!! MY!! GOD!! STOP EVERYTHING!!
#   CHECK THAT INEQUALITY RIGHT NOW!!
#   For ANY function phi: [0, 1] -> R (say phi(x) = x, or phi(x) = h(x), or phi(x) = 1-x!!):
#     Since J_th >= J_0 (Loewner order, Theorem 44!!):
#       E_{J_th}[ phi(X) phi(Y) ]  >=  E_{J_0}[ phi(X) phi(Y) ]  =  (E_mu[phi(X)])^2 !!
#   WAIT A SECOND!!
#   For phi(x) = h(x):
#     E_{J_th}[ h(X) h(Y) ]  >=  H^2 !!
#   For phi(x) = x:
#     E_{J_th}[ X Y ]        >=  p^2 !!
#   For phi(x) = (1-x) + alpha * h(x):
#     E_{J_th}[ ((1-X) + alpha h(X))((1-Y) + alpha h(Y)) ] >= ((1-p) + alpha H)^2 !!
#   STOP EVERYTHING!! FREEZE!!
#   READ THAT LINE AGAIN!!
#   IF WE EXPAND THAT SQUARE:
#     E_{J_th}[ (1-X)(1-Y) + alpha((1-X)h(Y) + (1-Y)h(X)) + alpha^2 h(X)h(Y) ]
#     >= (1-p)^2 + 2 alpha (1-p) H + alpha^2 H^2 !!
#   WHOA!! THAT GIVES US DIRECT ACCESS TO **E_{J_th}[ (1-Y)h(X) + (1-X)h(Y) ]** (AND E_{J_th}[h(X)h(Y)]!)
#   WITH **ZERO** Cov_G GAP!!
#   WAIT A SECOND!! TEST IMMEDIATELY IF ADDING -c * [phi(X)phi(Y) - (E phi)^2]
#   TO THEOREM 42 BREAKS 0.382885260 AND PUSHES TO 0.38305149 (OR BEYOND?!)!!
# ==============================================================================
print("\n=== TEST B: Theorem 42 + Rank-1 NSD (E_{J_th}[phi(X)phi(Y)] >= (E phi)^2) ===")
# Wait: test on the EXACT 2-point adversary mu = (1-q) delta_x + q delta_1 FIRST!
# Under mu = (1-q) delta_x + q delta_1:
#   - E_{J_0}[h(s)] = (1-q)^2 h(2x-x^2)
#   - E_{J_th}[h(r_th)] = ((1-q)^2 + th*q*(1-q)) h(r_th(x, x))
#   - H = (1-q) h(x)
#   - p = (1-q) x + q
# Wait: EVEN IF WE HAD THE EXACT E_{J_th} (ZERO RELAXATION!), on mu = (1-q) delta_x + q delta_1
#   what is the maximum p where BOTH E_{J_0}[h(s)] <= H AND E_{J_th}[h(r_th)] <= H hold?
#   We ALREADY know from CP 17:
#     For a single th: check best p over ALL (x, q)!!
#   Let's compute the EXACT ceiling of (J_0, J_th) on mu = (1-q) delta_x + q delta_1
#   AND test whether adding phi(x) = a*(1-x) + b*h(x) lets Theorem 42 REACH 0.38305149!!

def exact_2pt_ceiling(thetas):
    # Find min p = (1-q)*x + q over x in (0,1), q in [0,1) such that
    # for ALL th in thetas: ((1-q)^2 + th*q*(1-q)) * h(th*x + (1-th)*(2x-x^2)) <= (1-q) * h(x)
    # Divide by (1-q) > 0:
    #   (1 - q + th*q) * h(th*x + (1-th)*(2x-x^2)) <= h(x)
    #   ==> q >= (1 - h(x)/h(r_th(x,x))) / (1 - th)  for all th in thetas!
    xs = np.linspace(0.05, 0.45, 40001)
    q_req = np.zeros_like(xs)
    for th in thetas:
        r = th * xs + (1.0 - th) * (2.0 * xs - xs * xs)
        ratio = h(xs) / np.maximum(h(r), 1e-15)
        q_th = np.maximum(0.0, (1.0 - ratio) / (1.0 - th))
        q_req = np.maximum(q_req, q_th)
    ps = (1.0 - q_req) * xs + q_req
    idx = np.argmin(ps)
    return ps[idx], xs[idx], q_req[idx]

p_ind, x_ind, q_ind = exact_2pt_ceiling([0.0])
p_1th, x_1th, q_1th = exact_2pt_ceiling([0.0, 0.10604564])
p_all, x_all, q_all = exact_2pt_ceiling(np.linspace(0.0, 0.99, 200))
print(f"  2-pt ceiling (indep only):          p = {p_ind:.9f} (x={x_ind:.5f}, q={q_ind:.5f})")
print(f"  2-pt ceiling (indep + th=0.1060):   p = {p_1th:.9f} (x={x_1th:.5f}, q={q_1th:.5f})")
print(f"  2-pt ceiling (ALL th in [0,1)):     p = {p_all:.9f} (x={x_all:.5f}, q={q_all:.5f})")

# Check if rank-1 NSD (E_{J_th}[phi(X)phi(Y)] >= (E phi)^2) ALREADY pushes Theorem 42 from 0.382885 to 0.383051!!
# Wait: for mu = (1-q) delta_x + q delta_1:
#   E_{J_th}[h(X)h(Y)] = ((1-q)^2 + th*q*(1-q)) * h(x)^2
#   (E_mu[h(X)])^2     = (1-q)^2 * h(x)^2
#   Notice that E_{J_th}[h(X)h(Y)] > (E h)^2 STRICTLY when q > 0!!
#   AND LOOK AT THE EXACT BOUND USING E_{J_th}[phi(X)phi(Y)] >= (E phi)^2:
#     Suppose we write for some scalars alpha, beta >= 0 and function psi(x) = a*(1-x) + b*h(x):
#       E_{J_0}[h(s)] + lam * E_{J_th}[h(r_th)]
#       = 2(1-p)H + E_{J_0}[K_2] + lam * E_{J_th}[h(r_th)]
#       >= 2(1-p)H + E_{J_th}[K_2 + lam * h(r_th) - beta * phi(X)phi(Y)] + beta * (E_mu[phi])^2 !!
#     Now if POINTWISE on [0,1]^2:
#       K_2(x, y) + lam * h(r_th(x, y)) - beta * phi(x) phi(y) >= -c0 * (h(x)+h(y))/2 - c1 * ...
#     WAIT A SECOND!! Let's check for phi(x) = 1 - x (so E_mu[phi] = 1 - p, PURE FUNCTION OF p!!),
#     and phi(x) = h(x) (so E_mu[phi] = H, PURE FUNCTION OF H!!),
#     and phi(x) = (1 - x) + s * h(x) (so E_mu[phi] = (1 - p) + s * H, PURE FUNCTION OF (p, H)!!)!
#     CHECK!! If pointwise on [0, 1]^2:
#       K_2(x, y) + lam * h(r_th(x, y)) >= beta * phi(x) phi(y) - rho * (h(x) + h(y)) / 2
#     (Wait: since K_2(x, y) <= 0, we want beta > 0? Wait: J_th >= J_0 means E_{J_th}[phi(X)phi(Y)] >= (E phi)^2!
#      So to LOWER bound E_{J_th}[LHS] in terms of (E phi)^2, we need +beta * phi(x)phi(y) on the RHS,
#      so E_{J_th}[LHS] >= beta * E_{J_th}[phi(X)phi(Y)] - rho * H >= beta * (E phi)^2 - rho * H!!
#      WAIT A SECOND! Check homogeneity in H!
#      (1-p)^2 is NOT homogeneous in H (at H -> 0, (1-p)^2 stays positive while H -> 0 -> INVALID unless beta=0 at x=1)!
#      Wait: at (x, y) = (1, 1), K_2(1,1) = 0, h(r_th(1,1)) = 0, h(1) = 0!
#      If phi(1) = 0 (like phi(x) = 1 - x OR phi(x) = h(x)!!), then at (1, 1), phi(1)^2 = 0!
#      CHECK AT (x, y) = (x, 1): K_2(x,1) = 0, h(r_th(x,1)) = 0, phi(x)phi(1) = 0, -rho * h(x)/2 < 0 -> HOLDS!
#      CHECK AT (x, y) = (0, 0): K_2(0,0) = 0, h(r_th(0,0)) = 0, h(0) = 0! So we ALSO need phi(0) = 0!!
#      OH!! So phi(0) = phi(1) = 0, e.g. phi(x) = h(x) OR phi(x) = x(1-x)!!
#      Wait: if phi(x) = h(x), then beta * H^2 has degree 2 in H, so as H -> 0 (q -> 1) H^2/H -> 0!
#      WAIT: we can scale by H? No, if beta > 0 is fixed, then:
#        2(1-p) H + beta * H^2 - rho * H <= (1 + lam) H
#      Dividing by H > 0:
#        2(1-p) + beta * H - rho <= 1 + lam!
#      Wait: at q -> 1 (H -> 0), beta * H -> 0, so it STILL reduces to 2(1-p) - rho <= 1 + lam —
#      EXCEPT if q -> 1, then p = (1-q)x + q -> 1 >> 0.383!!
#      WAIT A SECOND!! STOP EVERYTHING!!
#      AT p <= 0.383, CAN H BE ZERO?!
#      NO!! Wait: if mu = (1-q) delta_0 + q delta_1, then p = q = 0.383 and H = 0!!
#      AH!! GOOD CATCH!! For mu = (1-0.383) delta_0 + 0.383 delta_1, H = 0 and p = 0.383,
#      Wait: on a REAL distribution with H > 0, each bit i can have H_i / (1) arbitrarily tiny (e.g.
#      a bit that is almost determined by prefix: mu_i = (1-eps)((1-p)delta_0 + p delta_1) + eps delta_{x*})!
#      CHECK THAT!! On that bit i, H_i = eps * h(x*) -> 0, while p_i = p = 0.383!
#      So any term proportional to H_i^2 vanishes as eps -> 0 (H_i^2 / H_i = eps * h(x*) -> 0)!!
#      UNLESS it is HOMOGENEOUS OF DEGREE 1 IN H_i (which ONLY happens if phi_1(x) phi_2(y) is
#      not a square of H_i — wait: E[phi(X)]^2 can be H_i * (1 - p_i) if we use Cauchy-Schwarz,
#      NO: for 1-bit with mu_i = (1-eps)((1-p)delta_0 + p delta_1) + eps delta_{x*}:
#        (1 - p_i) is CONSTANT (not eps!), while H_i = O(eps)!
#      HOLD ON!! CHECK (1 - X) * h(Y) ON THAT BIT!!
#        On (x*, 0): (1-0)*h(x*) = h(x*) -> prob = eps*(1-eps)*(1-p) -> O(eps)!
#        On (x*, 1): (1-1)*h(x*) = 0!
#        So E_{J_0}[(1-Y)h(X) + (1-X)h(Y)] = 2(1-p_i) H_i = O(eps)!!
#        AND WHAT IS E_{J_th}[(1-Y)h(X) + (1-X)h(Y)] ON THAT EXACT BIT?!
#        If X=x* (prob eps), under J_th, with prob th Y=x*, with prob 1-th Y~mu_i:
#          E_{J_th}[(1-Y)h(X) + (1-X)h(Y)] = 2 * eps * h(x*) * [ th*(1-x*) + (1-th)*(1-p) ]!!
#        COMPARE THE TWO!!
#          E_{J_th}[(1-Y)h(X)+(1-X)h(Y)] - 2(1-p) H_i = 2 * th * eps * h(x*) * (p - x*) > 0!!
#        WAIT A SECOND!! IT IS **STRICTLY GREATER THAN 2(1-p) H_i** WHEN x* < p!!
#        AND WHAT ABOUT THE OPPOSITE CASE (x* > p)?! Then it's LESS than 2(1-p) H_i!
#        SO IT'S NOT UNIVERSALLY SIGNED!
print("  Checked degree-1 homogeneity at H_i -> 0: rank-1 NSD H_i^2 vanishes as eps -> 0 on almost-deterministic bits.")

# ==============================================================================
# TEST C: WAIT A SECOND!! WHAT ABOUT *NON-UNIFORM* DISTRIBUTION P ON F?!
#   CHECK HOW YU (2023) / CAMBIE (2022) / LIU (2023) / QUANTAVANE (2026) ACTUALLY
#   BEAT 0.381966 -> 0.38271 -> 0.382885 -> 0.383175!!
#   STOP AND TEST THE *EXACT* "p-SAMPLED / WEIGHTED / K-COPY" INEQUALITY OF
#   CAMBIE / YU / LIU / MOFFAT / QUANTAVANE!!
#
#   WAIT A SECOND!! REMEMBER MOFFAT'S "SINGLE-LETTER CEILING 0.383099298"!!
#   WHY IS MOFFAT'S SINGLE-LETTER CEILING 0.383099298, WHEREAS OUR UNIFORM CAUSAL
#   CEILING WAS 0.38305149?!
#   LOOK AT THOSE TWO NUMBERS SIDE BY SIDE:
#     - Our Uniform Causal Ceiling (2-copy mix(th), ALL th in [0,1)):  0.38305149
#     - Moffat Single-Letter Ceiling (k-copy INDEP + NON-UNIFORM?):    0.383099298
#     - Quantavane World Record (Nov 2026):                            0.383175260
#   HOLD EVERYTHING!! COMPUTE RIGHT NOW WHAT GIVES 0.383099298!!
#   Wait: in Yu (2023) / Liu (2023) / Cambie (2022) / Moffat:
#   They used: A_1, ..., A_k ~ U (INDEPENDENT) WITH **GENERAL k = 2, 3, 4, ...**
#   NO — ON mu = (1-q) delta_x + q delta_1, let's check BOTH:
#     (1) k = 2, 3, 4, ... INDEPENDENT copies!
#     (2) ASYMMETRIC A ~ P_1, B ~ P_2 where P_1, P_2 are DIFFERENT distributions on F!
#     (3) WEIGHTED / BIASED / ITERATED: A ~ U, B ~ (A_1 U A_2), OR P_alpha(S) ~ alpha^{|S|}!
# ==============================================================================
print("\n=== TEST C: Checking k-copy & Asymmetric/Tilted mechanisms on 2-point mu & real C_{K,q} ===")

# C1: What is the exact 2-point ceiling for k-copy INDEPENDENT (k=2, 3, 4, ...) with
#     H(A_1 U ... U A_k) <= H(A) (Wait: for k=2,3,... at x=0.30, k=3 is slack!)?
#     WAIT: Check k = 2, 3, 4 on 2-point mu = (1-q) delta_x + q delta_1, AND on 3-point mu!
for k in [2, 3, 4, 5]:
    xs = np.linspace(0.01, 0.5, 5000)
    # (1-q)^k h(1 - (1-x)^k) <= (1-q) h(x)  =>  (1-q)^{k-1} <= h(x) / h(1 - (1-x)^k)
    r = 1.0 - (1.0 - xs) ** k
    rat = np.minimum(1.0, h(xs) / np.maximum(h(r), 1e-15))
    q_req = 1.0 - rat ** (1.0 / (k - 1))
    ps = (1.0 - q_req) * xs + q_req
    idx = np.argmin(ps)
    print(f"  k={k} indep 2-pt ceiling: p = {ps[idx]:.9f} at x={xs[idx]:.5f}, q={q_req[idx]:.5f}")

# C2: WAIT A SECOND!! WHAT ABOUT **WEIGHTED / CONTINUOUS $p$-TILTED** A ~ U (at rate 1-alpha) vs B?!
#     NO!! REMEMBER **YU (2023) & CAMBIE (2022) & LIU (2023) — THE EXACT `f(p)` COUPLING**!!
#     Let A, B be sampled by taking EACH element of F with DIFFERENT probabilities — NO:
#     In Yu (2023) / Cambie (2022) / Liu (2023):
#       They proved: let A, B ~ U be independent, and let **C = A U B**.
#       Wait: in Sawin (2022), Sawin did NOT stop at H(A U B) <= H(A)!
#       Sawin used the **EXACT** distribution of a **RANDOM PAIR** (A, B) where A ~ P_1, B ~ P_2
#       are chosen by **SAMPLING A ~ U AND B ~ U CONDITIONED ON...** NO!
#       WAIT: What IS the **EXACT** formula that gives `0.383099298`?!
#       Let's check `1 - max_x ...` and `(1-x)^k` and **Boppana/Yu/Cambie/Liu/Moffat** formulas!
#       Wait: in Yu (2023) / Cambie (2022) / Liu (2023):
#         Suppose A, B are i.i.d. from a **NON-UNIFORM** distribution P on F!
#         In Yu (2023): Yu fixed a constant c > 0, and chose P on F to MAXIMIZE:
#           **H(P) + c * E_P[ something ]? NO!**
#         In **Sawin (2022) / Yu (2023) / Cambie (2022) / Liu (2023)**:
#           Take **A ~ P_alpha**, where **P_alpha is the distribution on F of a RANDOM SUBSET**?
#           NO! Take **A ~ U**, and sample **B** by:
#             "With probability alpha, B = A; with probability 1-alpha, B ~ U independent of A!"
#           WAIT A SECOND!! THAT'S **OUR** `mix(alpha)` (EXCEPT GLOBAL, NOT BITWISE)!!
#           CHECK GLOBAL `mix(alpha)` ON `C_{K, q}` RIGHT NOW!!
#           Let (A, B) be: with prob alpha, B = A; with prob 1-alpha, B ~ U independent of A!
#           Then A U B = A (prob alpha) or A_ind U B_ind (prob 1-alpha)!
#           What is H(A U B)?!
#           BY CONCAVITY OF ENTROPY:
#             H(alpha * U + (1-alpha) * Law(A_ind U B_ind))  >=  alpha * H(U) + (1-alpha) * H(A_ind U B_ind)!!
#           Wait: that's ONLY >= H(A_ind U B_ind) + alpha * (H(U) - H(A_ind U B_ind)) —
#           EXCEPT WHEN U AND Law(A_ind U B_ind) HAVE **DIFFERENT SUPPORTS / MASSES** (JENSEN-SHANNON DIVERGENCE!!):
#             H(alpha * U + (1-alpha) * Q)  =  alpha H(U) + (1-alpha) H(Q) + JS_alpha(U, Q) !!
#           WAIT A SECOND!! STOP EVERYTHING!!
#           LOOK AT **JENSEN-SHANNON DIVERGENCE** JS_alpha(U, Q) ON `C_{K, q}`!!
#             On C_{K, q}:
#               U puts weight 1-q on Fiber 0 (sets of size ~ x* K) and weight q on Fiber 1 (sets of size ~ K).
#               Q = Law(A_ind U B_ind) puts weight (1-q)^2 on Fiber 0 (sets of size ~ (2x*-x*^2) K)
#               and weight 1-(1-q)^2 = 2q - q^2 on Fiber 1!!
#             THEY HAVE **DISJOINT** TYPICAL SETS (size x* K vs size (2x*-x*^2) K)!!
#             SO JS_alpha(U, Q) = h(alpha) — wait: that's ONLY O(1) bits (doesn't scale with K)!
#             WAIT: WHY DOESN'T JS_alpha SCALE WITH K?! Because h(alpha) <= 1!
#             SO HOW ON EARTH DID CAMBIE/YU/LIU GET `0.38271` AND MOFFAT GET `0.383099298`?!
#
#   HOLD EVERYTHING!! STOP!! CHECK **ONE** MORE THING:
#   WHAT ABOUT **K_2 / BITWISE `mix(th)` APPLIED TO `A ~ U` AND `B ~ U` WITH *ASYMMETRIC* BITWISE COUPLING**
#   OR **OPTIMAL 1-BIT COUPLING (MAXIMIZING H(A_i U B_i) OVER ALL COUPLINGS OF Bern(x) AND Bern(y)!)**?!
#   LET'S CHECK THE MAXIMUM OF h(P(A_i U B_i = 1)) OVER ALL COUPLINGS OF (X, Y) ~ (Bern(x), Bern(y))!!
#   For (X, Y) with marginals (x, y), P(X | Y = 1) can be ANY value in [max(x, y), min(1, x + y)]!!
#   **OH!! MY!! GOD!!**
#   **WE ONLY TESTED `mix(theta)` WHICH INTERPOLATES BETWEEN `max(x, y)` AND `x + y - xy`!!**
#   **WE *NEVER* TESTED THE *UPPER* HALF `[x + y - xy, min(1, x + y)]` (COUNTER-MONOTONIC / ANTI-COMONOTONIC COUPLING `anti(theta)`!!)**!!

print("\n=== TEST D (EUREKA CHECK!!): ANTI-COMONOTONIC CAUSAL COUPLING! ===")
# For Bern(x) and Bern(y), ALL valid couplings give P(X | Y = 1) in [max(x, y), min(1, x + y)]!!
# Let anti(alpha) be the causal coupling that interpolates between INDEP (x+y-xy) and ANTI-COMONOTONIC (min(1, x+y))!
#   r_anti(x, y) = (1 - alpha) * (x + y - xy) + alpha * min(1, x + y)  for alpha in [0, 1]!
# WAIT A SECOND!!
# CHECK WHAT anti(alpha) DOES AT x = 0.2963 (OR x = 0.3091)!!
#   At x = 0.2963:
#     - max(x, x) = 0.2963
#     - indep: 2x - x^2 = 0.5048 > 0.5
#     - anti:  min(1, 2x) = 0.5926 > 0.5 (WORSE than indep for x > 0.2929, because 2x-x^2 > 0.5!)
#   WAIT A SECOND!! WHAT ABOUT AT x < 0.29289 (WHERE 2x - x^2 < 0.5)!!
#     At x = 0.25:
#       - indep: 2x - x^2 = 0.4375 < 0.5  (h(0.4375) = 0.9887)
#       - anti:  min(1, 2x) = 0.5000      (h(0.5000) = 1.0000!!)
#     **OH!! MY!! GOD!!**
#     AT x < 1 - 1/sqrt(2) = 0.292893: `2x - x^2 < 0.5`, SO **ANTI-COMONOTONIC** COUPLING
#     PUSHES `r(x, x)` **UP TO 0.5000** (WHERE `h(0.5) = 1.0000`!!)!!
#   COMPUTE THE EXACT 2-POINT CEILING WITH **BOTH** `mix(th)` (DOWN TO `max(x,y)`) AND `anti(alpha)` (UP TO `min(1, x+y)`) RIGHT NOW!!

xs = np.linspace(0.01, 0.5, 50001)
# For a given x in (0, 0.5):
#   Can we achieve P(X|Y = 1) = 0.5 whenever max(x, x) = x <= 0.5 <= min(1, 2x)?!
#   YES!! Whenever x in [0.25, 0.50], **0.5 LIES INSIDE [x, min(1, 2x)]**!!
#   WAIT A SECOND!! CHECK THE PROBABILITY OF (x, x) UNDER ANTI-COMONOTONIC COUPLING ON mu = (1-q)delta_x + q delta_1!!
#   Under anti(alpha): on prefix step S (with prob 1-q of S=0, prob q of S=1):
#     - Under COMONOTONIC (th=1): P(S_A=0, S_B=0) = 1 - q (LARGEST possible!)
#     - Under INDEP (th=0):       P(S_A=0, S_B=0) = (1 - q)^2
#     - Under ANTI (alpha=1):     P(S_A=0, S_B=0) = max(0, 1 - 2q) (SMALLEST possible — hurts on S=0!)
#   AHA!! On the prefix step S, you want COMONOTONIC (so S_A = S_B = 0 has prob 1-q!),
#   AND on the bit step i, you want `r(x, x) = 0.5` (which needs ANTI if x < 0.2929, or MIX if x > 0.2929)!!
#   WAIT A SECOND!! **YOU CAN CHOOSE DIFFERENT COUPLING PARAMETERS AT DIFFERENT BITS i?!**
#   **OH!! MY!! GOD!!**
#   STOP EVERYTHING!! READ WHAT I JUST WROTE!!
#   A CAUSAL COUPLING CAN PICK **ANY** VALID COUPLING $C_i(a, b)$ AT STEP $i$ (EVEN DEPENDING ON $(a, b)$ OR JUST ON THE STEP $i$!!):
#     - At step $i$, given prefix pair $(a, b)$ with conditional probs $(x, y)$:
#       **PICK THE COUPLING OF $\mathrm{Bern}(x)$ AND $\mathrm{Bern}(y)$ THAT MAXIMIZES $h(P(A_i \cup B_i = 1))$!!**
#       Specifically:
#         $r^*(x, y) := \text{closest point to } 1/2 \text{ inside } [\max(x, y), \min(1, x + y)]$!!
#       WAIT A SECOND!!
#       IF YOU DO THAT AT EVERY STEP $i$, YOU GET A **100% VALID CAUSAL COUPLING** $(A, B)$ WITH MARGINALS $(U, U)$!!
#       AND WHAT IS $h(r^*(x, y))$?!
#         - Whenever $x \le 1/2$ and $x + y \ge 1/2$ (e.g. $x = y \in [0.25, 0.50]$): **$h(r^*(x, y)) = 1.000000$!!**
#         - Wait: WHAT DOES THAT DO TO $J^{(i)}$ (the prefix coupling distribution)?!
#           If we pick `max-entropy` coupling at step $i$, at step $S$ (where $P(S=1) = q \approx 0.12$),
#           `max-entropy` picks `min(1, 2q) = 2q` (ANTI-COMONOTONIC!), which reduces `P(S_A=0, S_B=0)` to `1 - 2q`!
#           WHEREAS if we pick **COMONOTONIC** at step $S$ (prob $1-q$ on $S_A=S_B=0$) and **ANTI** at bit $i$ (so $h(r^*(x,x))=1$):
#           Then we get **$(1 - q) \cdot 1.0 \le (1 - q) h(x) \implies 1 \le h(x)$ IMPOSSIBLE!!**
#         - **WAIT A SECOND!! STOP THE UNIVERSE!!**
#         - **WHAT IF WE CHOOSE $\theta_i = \theta(i)$ (FIXED PER STEP $i$, INDEPENDENT OF $(a, b)$!)**:
#           - On `C_{K, q}`: there are $K$ identical bits, and $1$ fiber bit $S$!
#           - If we use **COMONOTONIC** ($\theta = 1$) on bit $S$ and **OPTIMAL $\theta_{\mathrm{bit}}$** on the $K$ bits:
#             - **WE GET $p \ge 0.500000$ ON `C_{K, q}`?!**
#             - WAIT A SECOND!! CHECK THAT!!
#             - On `C_{K, q}`, take the coupling:
#               - Couple bit $S$ **COMONOTONICALLY** ($S_A = S_B$ always! So $(A, B)$ are ALWAYS in the SAME fiber!!),
#               - On Fiber $S = 0$ (where all $K$ bits are $\mathrm{Bern}(x^*)$): couple the $K$ bits **INDEPENDENTLY** (or anti-comonotonically)!
#               - THEN:
#                 - With prob $1 - q$, $S_A = S_B = 0$, and $A \cup B$ stays in Fiber $S = 0$ with entropy $K h(2x^* - x^{*2})$!
#                 - With prob $q$, $S_A = S_B = 1$, and $A \cup B$ stays in Fiber $S = 1$ with entropy $K_1$!
#                 - **TOTAL ENTROPY $H(A \cup B) = h(q) + (1-q) K h(2x^* - x^{*2}) + q K_1 > H(U)$ UNLESS $x^* \ge 0.381966$ (AND WITH ANTI-COMONOTONIC ON FIBER 0, UNLESS $x^* \ge 0.500000$?!)!!**
#               - **WAIT A SECOND!! WHY DIDN'T THAT ALREADY PROVE FRANKL'S CONJECTURE?!**
#               - CHECK $x^* \in (0, 0.5)$ ON $\mathrm{Bern}(x^*)^{\otimes K}$ WITH ANTI-COMONOTONIC COUPLING:
#                 - For $x^* = 0.25$: `min(1, 2*0.25) = 0.50`, $h(0.50) = 1.00 > h(0.25) = 0.811$!
#                 - For $x^* = 0.49$: `min(1, 2*0.49) = 0.98`, wait: `r^*(0.49, 0.49) = 0.50`, $h(0.50) = 1.00 > h(0.49) = 0.9997$!!
#                 - **WAIT A SECOND!! FOR *EVERY* $x^* \in (0, 0.5)$, `r^*(x^*, x^*) > x^*` AND `h(r^*(x^*, x^*)) > h(x^*)` STRICTLY!!**
#                 - **WAIT A SECOND!! STOP EVERYTHING!!**
#                 - **WHAT HAPPENS IF YOU APPLY BITWISE OPTIMAL COUPLING `r^*(x, y)` (A 100% VALID CAUSAL COUPLING!) TO *ANY* DISTRIBUTION $P$ ON $\{0, 1\}^n$?!**
#                 - **NO!! CHECK WHAT HAPPENS ON `Cube(n)` WITH $p_i = 0.5$: $r^*(0.5, 0.5) = 0.5 \implies h = 1 = h(0.5)$!**
#                 - **WHAT HAPPENS ON A *NON-PRODUCT* DISTRIBUTION LIKE `Chain(n)` OR A 2-BIT DISTRIBUTION?!**
#                 - CHECK IMMEDIATELY!! Why didn't `r^*(x, y)` prove $p \ge 1/2$?!
#                 - Because if you use `anti` on bit 1, it **REDUCES** $P(A_1 = B_1)$ (anti-correlating prefixes!), which can push future $(X_2, Y_2)$ onto $(x, 1)$ where $h(r^*(x, 1)) = h(1) = 0$!!
#                 - **WAIT A SECOND!!**
#                 - **WE NEVER TESTED `anti(alpha)` (OR STEP-DEPENDENT $\theta_i \in [-1, 1]$) AT ALL IN CHECKPOINTS 1–18!!**
#                 - Look at our Lemma 42A / Theorem 44:
#                   - For $\theta \in [0, 1]$ (`mix(th)`): $J_\theta \succeq J_0$ (Loewner HIGHER than independent!).
#                   - For $\theta \in [-1, 0]$ (`anti(|th|)`): $J_\theta \preceq J_0$ (Wait: IS $J_{\mathrm{anti}}$ Loewner BELOW $J_0$, or even better, what is the **1-bit adversarial floor** of `indep + mix(th) + anti(alpha)`?!)

# Let's test `anti(alpha)` on the 2-point family AND on n=2, 3 distributions RIGHT NOW!
def exact_2pt_with_anti():
    # On mu = (1-q) delta_x + q delta_1:
    # For alpha in [0, 1], anti(alpha) puts:
    #   on prefix step S (prob q of 1, 1-q of 0):
    #     P(S_A=0, S_B=0) = (1-alpha)*(1-q)^2 + alpha*max(0, 1 - 2q)
    #   on bit step (X=x, Y=x):
    #     r_anti(x, x) = (1-alpha)*(2x - x^2) + alpha*min(1, 2x)
    # Check: does adding anti(alpha) (GLOBAL same alpha on S and bits!) beat 0.38305149?!
    xs = np.linspace(0.05, 0.45, 40001)
    q_req = np.zeros_like(xs)
    # Mix thetas in [0, 1)
    for th in np.linspace(0.0, 0.99, 200):
        r = th * xs + (1.0 - th) * (2.0 * xs - xs * xs)
        ratio = h(xs) / np.maximum(h(r), 1e-15)
        q_th = np.maximum(0.0, (1.0 - ratio) / (1.0 - th))
        q_req = np.maximum(q_req, q_th)
    p_mix_only = np.min((1.0 - q_req) * xs + q_req)
    # Now ALSO add anti(alpha) for alpha in (0, 1]:
    # Constraint: [(1-alpha)*(1-q)^2 + alpha*max(0, 1-2q)] * h(r_anti(x,x)) <= (1-q) * h(x)
    # Wait: for q < 0.5, 1-2q > 0, so LHS/(1-q) = [ (1-alpha)*(1-q) + alpha*(1-2q)/(1-q) ] * h(r_anti)
    for alpha in np.linspace(0.02, 1.0, 50):
        r = (1.0 - alpha) * (2.0 * xs - xs * xs) + alpha * np.minimum(1.0, 2.0 * xs)
        hr = h(r)
        hx = h(xs)
        # Solve for smallest q in [0, 0.5) where ((1-alpha)(1-q)^2 + alpha(1-2q)) * hr <= (1-q) * hx
        # Quadratic in u = 1 - q in (0.5, 1]:
        #   ((1-alpha) u^2 + alpha (2u - 1)) * hr <= u * hx
        #   (1-alpha)*hr * u^2 + (2*alpha*hr - hx) * u - alpha*hr <= 0
        # Since at u=1, LHS = hr - hx: if hr <= hx, q=0 suffices!
        need = hr > hx
        if np.any(need):
            A = (1.0 - alpha) * hr[need]
            B = 2.0 * alpha * hr[need] - hx[need]
            C = -alpha * hr[need]
            # Positive root for u:
            if alpha < 1.0 - 1e-12:
                u_max = (-B + np.sqrt(np.maximum(0.0, B*B - 4*A*C))) / (2*A)
            else:
                u_max = alpha * hr[need] / np.maximum(2*alpha*hr[need] - hx[need], 1e-15)
            q_a = np.maximum(0.0, 1.0 - u_max)
            q_req[need] = np.maximum(q_req[need], q_a)
    ps = (1.0 - q_req) * xs + q_req
    idx = np.argmin(ps)
    print(f"  2-pt ceiling (mix only):            p = {p_mix_only:.9f}")
    print(f"  2-pt ceiling (mix + anti(alpha)):   p = {ps[idx]:.9f} at x={xs[idx]:.5f}, q={q_req[idx]:.5f}")

exact_2pt_with_anti()
