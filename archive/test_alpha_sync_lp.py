import math, numpy as np
from scipy.optimize import linprog

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== 1. Minimax LP over asymptotic blocks: Bern(p) + (1-p/q)*d0 + (p/q)*Bern(q)^m + 3-layer_m ===")
# Wait: ALSO check general (w_k, q_k) mixtures AND finite-m blocks where alpha = O(1/m) is NOT needed!
# First check the exact curve f_mu(alpha) for:
#  (a) Bern(q) for q in (0, p]
#  (b) (1 - p/q)*d0 + (p/q)*Bern(q)^m for q in [p, 1) (m -> inf)
#  (c) 3-layer_m(p): f(0) = 1 - 2p, f(alpha) = -(1 - alpha) for alpha > 0
#  (d) k-layer_m(p): e.g. prob (1-lam) at 0, prob lam uniformly on sets of size m - k (marginal = lam*(m-k)/m -> lam = p)
#      WAIT A SECOND! Check k-layer_m for k=2, 3, ...!
#      For fixed k, as m -> inf:
#      A = 0 (1-p), A in cloud of size m-k (p, entropy ~ k*log2(m)).
#      At alpha = 0: A, B both in cloud -> C = [m] w.p. 1 (entropy 0), A=0,B in cloud -> entropy k*log2(m).
#        So f(0) = 1 - 2p (SAME!).
#      At fixed alpha in (0, 1): A in cloud has k zeros; each zero is in S w.p. alpha.
#        Suppose j of the k zeros are in S (Binomial(k, alpha)).
#        Then B has those j zeros in S, and its other (k-j) zeros are uniform in S^c, disjoint from A's other (k-j) zeros w.p. 1!
#        So C = A | B has EXACTLY those j zeros!
#        Conditional entropy of C given S is ~ j * log2(m)!
#        Expected j = k * alpha => H(C^(alpha)) ~ alpha * k * log2(m) => f(alpha) = -(1 - alpha) (STILL EXACTLY -(1 - alpha)!!).
#  (e) WAIT A SECOND!! WHAT ABOUT A BLOCK WITH TWO CORRELATED COORDINATES OR A GRAPH / SUBCUBE BLOCK?!
#      E.g. a distribution on {0,1}^m with m -> inf where H(A_S) = alpha * H(A),
#      WAIT: we PROVED H(C^(alpha)) >= E[H(A_S)] >= alpha * H(A), so f(alpha) >= -(1 - alpha) ALWAYS!!
#      CAN A BLOCK HAVE f(0) < 1 - 2p AND f(alpha) = -(1 - alpha)?!
#      LET'S CHECK!!
#      What about: (1 - w1 - w2)*delta_0 + w1*(3-layer_m) + w2*delta_1 ?!
#      Marginal = w1 + w2 = p.
#      At alpha = 0:
#        A=0, B in 3L (2*(1-p)*w1): C in 3L (entropy log2 m)
#        Everything involving delta_1 gives C = 1 (entropy 0)!
#        So H(C^(0)) = 2*(1-p)*w1 * log2(m), while H(A) = w1 * log2(m)!!
#        WAIT A SECOND!!
#        f(0) = 2*(1 - p) - 1 = 1 - 2p STILL!! (Adding delta_1 does NOT reduce f(0) because w1 cancels, wait:
#        if w2 > 0, then prob(A=0) = 1 - w1 - w2 = 1 - p, so 2*(1-p) - 1 = 1 - 2p STILL!!)
#      WAIT A MINUTE!! WHAT IF WE HAVE TWO DIFFERENT CLOUDS, OR A CLOUD ON SETS OF WEIGHT (1-delta)*m (i.e. Bern(q)^m)?
#      For Bern(q)^m + delta_0, let's check the LP over all these blocks!

alphas = np.concatenate([[0.0], np.linspace(0.02, 0.98, 49), [0.995, 0.999]])

def check_lp_for_p(p):
    # Build matrix M of shape (num_blocks, num_alphas), M[b, a] = f_b(alpha_a)
    rows = []
    names = []
    # 1. Bern(q) for q in [0.01, p]
    for q in np.linspace(0.05, p, 30):
        hq = h_bin(q)
        row = [(h_bin(q + (1.0 - a)*q*(1.0 - q)) - hq) / hq for a in alphas]
        rows.append(row)
        names.append(f"Bern({q:.4f})")
    # 2. (1 - p/q)*d0 + (p/q)*Bern(q)^m for q in [p, 0.999]
    for q in np.linspace(max(p, 0.05), 0.995, 80):
        lam = p / q
        hq = h_bin(q)
        h2 = h_bin(2*q - q*q)
        row = []
        for a in alphas:
            if a == 0.0:
                val = (2*lam*(1-lam)*hq + lam*lam*h2 - lam*hq) / (lam*hq)
            else:
                val = (h_bin(q + (1.0 - a)*q*(1.0 - q)) - hq) / hq
            row.append(val)
        rows.append(row)
        names.append(f"d0+Bern({q:.4f})")
    # 3. 3-layer_m(p)
    row = [1.0 - 2*p if a == 0.0 else -(1.0 - a) for a in alphas]
    rows.append(row)
    names.append("3-layer")

    M = np.array(rows) # (B, A)
    # Find probability distribution nu over alphas maximizing min_b (M @ nu)[b]
    # Variables: [nu_0, ..., nu_{A-1}, t]
    # Maximize t  <=> minimize -t
    # s.t. M @ nu - t >= 0  <=>  -M @ nu + t <= 0
    #      sum nu = 1, nu >= 0
    B, A = M.shape
    c = np.zeros(A + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-M, np.ones((B, 1))])
    b_ub = np.zeros(B)
    A_eq = np.zeros((1, A + 1))
    A_eq[0, :A] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0, None)] * A + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    val = -res.fun
    nu = res.x[:A]
    # Dual weights on blocks (tight constraints)
    slacks = M @ nu - val
    tight = [names[i] for i in range(B) if slacks[i] < 1e-6]
    active_a = [(round(float(alphas[j]), 4), round(float(nu[j]), 5)) for j in range(A) if nu[j] > 1e-5]
    return val, active_a, tight

for p in np.linspace(0.382, 0.410, 15):
    val, active_a, tight = check_lp_for_p(p)
    print(f"p={p:.4f}: minimax_val = {val:+.7f} | active_alpha={active_a[:4]} | tight={tight[:3]}")
