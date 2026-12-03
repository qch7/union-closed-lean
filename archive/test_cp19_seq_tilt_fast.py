import numpy as np
from scipy.optimize import minimize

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

print("=== TEST 1: Exact 1D gain of Sequential Tilting P_f on constant X = x ===", flush=True)
qs = np.linspace(1e-4, 0.9999, 2000)
h2q = h(2*qs - qs*qs)
for x in [0.20, 0.29289, 0.35, 0.382, 0.40, 0.45, 0.49, 0.50, 0.51]:
    ce = CE(qs, x)
    ratios = h2q / ce
    i = np.argmax(ratios)
    print(f"  x = {x:.5f}: max_q [h(2q-q^2) / CE(q,x)] = {ratios[i]:.7f} at q* = {qs[i]:.5f} (plain = {h(2*x-x*x)/h(x):.7f})", flush=True)

# ==============================================================================
# TEST 2: WAIT A SECOND!! CHECK SEQUENTIAL TILTING P_f ON **F_sym** AND ON THE
#   **1-BIT SELECTOR 2-POINT FAMILY** mu = (1-q) delta_x + q delta_1!!
#   Under U: selector S ~ Bern(q). If S=1, all bits = 1; if S=0, all bits ~ Bern(x).
#   Under P_f (for ANY f with f(0)=0, f(1)=1):
#     - Selector S ~ Bern(f(q))!
#     - Given S = 0 (prob 1 - f(q)): all bits ~ Bern(f(x))!
#     - Given S = 1 (prob f(q)): all bits = 1!
#   Wait: EVEN IF THE SELECTOR IS *NOT* 1 BIT — suppose the selector is a HASH/BLOCK
#   so that under P_f the probability of being in S=1 is SOME q_f in [0, 1],
#   AND suppose f(x) = x^gamma (OR ANY FIXED f)!
#   WAIT A SECOND!!
#   WHAT IS THE **WORST-CASE** (FIXED q_f = q, i.e., IGNORING THAT P_f ALSO SHRINKS q -> f(q)!!)
#   CEILING OF SEQUENTIAL TILTING P_f ON mu = (1 - q) delta_x + q delta_1?!
#   COMPUTE IT RIGHT NOW!!
#     Condition: (1 - q)^2 * h(2 f(x) - f(x)^2) <= (1 - q) * CE(f(x), x)
#     ==> 1 - q <= CE(f(x), x) / h(2 f(x) - f(x)^2)
#     ==> p = 1 - (1 - q)(1 - x) >= 1 - (1 - x) * min_{q_val in (0,1)} [ CE(q_val, x) / h(2 q_val - q_val^2) ] !!
# ==============================================================================
print("\n=== TEST 2: WORST-CASE (EVEN WITH q_f = q UNSHRUNK!!) 2-POINT CEILING OF P_f ===", flush=True)
xs = np.linspace(0.05, 0.50, 2001)
p_bound_unshrunk = np.zeros_like(xs)
q_opt_arr = np.zeros_like(xs)
for idx, x in enumerate(xs):
    ce = CE(qs, x)
    ratio = ce / np.maximum(h2q, 1e-15)
    j = np.argmin(ratio)
    p_bound_unshrunk[idx] = 1.0 - (1.0 - x) * min(1.0, ratio[j])
    q_opt_arr[idx] = qs[j]
i_min = np.argmin(p_bound_unshrunk)
print(f"  EVEN WITH ZERO SELECTOR SHRINKAGE (q_f = q!!):")
print(f"  min_{{x in (0, 0.5]}} p = {p_bound_unshrunk[i_min]:.9f} at x = {xs[i_min]:.6f}, f(x) = {q_opt_arr[i_min]:.6f}!!")
print(f"  Compare Moffat (0.383099298) and Quantavane WORLD RECORD (0.383175260)!!")

# NOW CHECK WITH **EXACT 1-BIT SELECTOR SHRINKAGE** (q_f = f(q)!) FOR f(x) = x^gamma!!
print("\n=== TEST 3: WITH 1-BIT SELECTOR SHRINKAGE (q_f = f(q)) FOR f(x) = x^gamma ===", flush=True)
for gam in [1.0, 1.2, 1.5, 2.0, 3.0, 5.0]:
    # Under P_f: q_f = q^gam, body = x^gam!
    # Condition: (1 - q^gam) * h(2 x^gam - x^{2 gam}) <= CE(x^gam, x)
    # ==> q^gam >= 1 - CE(x^gam, x) / h(2 x^gam - x^{2 gam})
    fx = xs ** gam
    ce = CE(fx, xs)
    hr = h(2*fx - fx*fx)
    qg = np.maximum(0.0, 1.0 - ce / np.maximum(hr, 1e-15))
    q_req = qg ** (1.0 / gam)
    p_req = 1.0 - (1.0 - q_req) * (1.0 - xs)
    im = np.argmin(p_req)
    print(f"  gam={gam:.1f}: min p = {p_req[im]:.9f} at x={xs[im]:.5f}, q={q_req[im]:.5f}")

# ==============================================================================
# TEST 4: WAIT A SECOND!! CHECK A *FIXED* FUNCTION f(x) (SAME f FOR ALL x!)
#   ON THE 2-POINT ADVERSARY (EVEN WITH ZERO SELECTOR SHRINKAGE q_f = q!!):
#   Wait: in Test 2 we picked f(x) = q_opt(x) — WHICH IS A SINGLE FIXED FUNCTION f: [0,1]->[0,1]!!
#   CHECK WHAT HAPPENS AT THE **ACTUAL** POINTWISE KERNEL (JUST LIKE THEOREM 42!!)
#   FOR A **FIXED** FUNCTION f: [0, 1] -> [0, 1] (WITH f(0)=0, f(1)=1)!!
# ==============================================================================
print("\n=== TEST 4: CHECKING FIXED f(x) ON ALL (x, y) IN [0, 1]^2 (WAIT A SECOND!!) ===", flush=True)
# Wait: for A, B ~ P_f (independent!), we have:
#   sum_i E_{P_f x P_f}[ h(f(X_i) + f(Y_i) - f(X_i) f(Y_i)) ] <= sum_i E_{P_f}[ CE(f(X_i), X_i) ] !!
# WAIT A MINUTE!!
# Remember: under P_f, we DO NOT know E_{P_f}[X_i] <= p_max!!
# CHECK THAT!! On a REAL UC family F, CAN E_{P_f}[X_i] be LARGER than p_max?!
# LET'S TEST ON REAL UC FAMILIES RIGHT NOW!!
def check_real_uc_pf(name, k, F, gam=2.0):
    N = 1 << k
    P = np.zeros(N); P[F] = 1.0 / len(F)
    bits = np.array([[(x >> j) & 1 for j in range(k)] for x in range(N)], dtype=np.float64)
    p_U = P @ bits
    X_cond = np.zeros((k, N))
    for i in range(k):
        mask = (1 << i) - 1; bit = 1 << i
        for pref in range(1 << i):
            idx = [x for x in range(N) if (x & mask) == pref]
            w = sum(P[x] for x in idx)
            if w > 1e-15:
                p1 = sum(P[x] for x in idx if (x & bit)) / w
                for x in idx: X_cond[i, x] = p1
    Pf = np.ones(N)
    for i in range(k):
        fx = X_cond[i] ** gam
        bit_i = (np.arange(N) >> i) & 1
        Pf *= np.where(bit_i == 1, fx, 1.0 - fx)
    # Compare E_U[X_i] vs E_{Pf}[X_i] vs E_{Pf}[f(X_i)]!
    E_Pf_X = [float(np.dot(Pf, X_cond[i])) for i in range(k)]
    E_Pf_fX = list(Pf @ bits)
    # Also check LHS_cr vs RHS!
    rhs = sum(float(np.dot(Pf, CE(X_cond[i]**gam, X_cond[i]))) for i in range(k))
    lhs = 0.0
    for i in range(k):
        fx = X_cond[i] ** gam
        S = fx[:, None] + fx[None, :] - fx[:, None]*fx[None, :]
        lhs += float(Pf @ h(S) @ Pf)
    print(f"  {name:14s} (gam={gam}): p_U={np.round(p_U,3)} | E_Pf[X]={np.round(E_Pf_X,3)} | p_Pf={np.round(E_Pf_fX,3)} | lhs={lhs:.4f} <= rhs={rhs:.4f}", flush=True)

check_real_uc_pf("Cube(4)", 4, list(range(16)), 2.0)
check_real_uc_pf("Chain(4)", 4, [0, 1, 3, 7, 15], 2.0)
check_real_uc_pf("Chain(4)_rev", 4, [0, 8, 12, 14, 15], 2.0)
check_real_uc_pf("M3", 3, [0, 1, 2, 4, 7], 2.0)
