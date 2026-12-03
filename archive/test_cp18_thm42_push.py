import math, random
import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 0.0, 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        res = -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x))
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, res)

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

# ==============================================================================
# TEST 1: Can 3-copy (or k-copy) NSD kernel + mix(theta) push Theorem 42 higher?
# ==============================================================================
print("=== TEST 1: Exact k=3 Independent + mix(theta) 2-copy / 3-copy NSD Ceiling ===")
# Wait: recall Lemma 42A for k=2:
#   K2(x, y) = h(x+y-xy) - (1-y)h(x) - (1-x)h(y) = -(1/ln2) sum_{m>=2} f_m(x) f_m(y) / (m(m-1)) <= 0 (NSD!)
# What about k=3 independent copies (X, Y, Z) ~ mu^{\otimes 3}?
# Let u=1-x, v=1-y, w=1-z.
#   (ln 2) * h(1 - uvw) = -(1 - uvw) ln(1 - uvw) - uvw ln(uvw)
#   -uvw ln(uvw) = vw(-u ln u) + uw(-v ln v) + uv(-w ln w)
#   Compare with: vw h(x) + uw h(y) + uv h(z):
#     (ln 2) * [h(1-uvw) - vw h(x) - uw h(y) - uv h(z)]
#     = uvw - sum_{m>=2} (uvw)^m/(m(m-1)) - vw(u - sum u^m/(m(m-1))) - uw(v - sum v^m/(m(m-1))) - uv(w - sum w^m/(m(m-1)))
#     = -2 uvw + sum_{m>=2} (vw u^m + uw v^m + uv w^m - (uvw)^m) / (m(m-1))
# Wait: compare with -sum_{m>=2} [f_m(x) f_m(y) w + f_m(x) f_m(z) v + f_m(y) f_m(z) u - f_m(x) f_m(y) f_m(z)] / (m(m-1))!
# CHECK THIS ALGEBRAIC IDENTITY:
#   f_m(x) f_m(y) w + f_m(x) f_m(z) v + f_m(y) f_m(z) u - f_m(x) f_m(y) f_m(z)
#   Wait: let a=u, b=v, c=w, A=u^m, B=v^m, C=w^m:
#     (a-A)(b-B)c + (a-A)(c-C)b + (b-B)(c-C)a - (a-A)(b-B)(c-C)
#     = 2abc - (Abc + aBc + abC) + ABC !!
#   OHHHHHH!! IT IS AN **EXACT** IDENTITY!!
#   Look:
#     K3(x,y,z) := h(1 - uvw) - vw h(x) - uw h(y) - uv h(z)
#     = -(1/ln2) * sum_{m>=2} [ (u-u^m)(v-v^m)w + (u-u^m)(w-w^m)v + (v-v^m)(w-w^m)u - (u-u^m)(v-v^m)(w-w^m) ] / (m(m-1))
#   CHECK ITS EXPECTATION UNDER mu^{\otimes 3}:
#     E_{mu^{\otimes 3}}[h(1-uvw)] = 3 (1-p)^2 H + E_{mu^{\otimes 3}}[K3(X,Y,Z)]!
#   Wait: is K3(x,y,z) <= K3 under J_3 = E_G[nu_G^{\otimes 3}]? Let's check numerically!!
xs = np.linspace(0.01, 0.99, 100)
# Verify the identity first!
u, v, w = 0.7, 0.6, 0.4
x, y, z = 1-u, 1-v, 1-w
lhs = h_s(1 - u*v*w) - v*w*h_s(x) - u*w*h_s(y) - u*v*h_s(z)
rhs = -sum(((u-u**m)*(v-v**m)*w + (u-u**m)*(w-w**m)*v + (v-v**m)*(w-w**m)*u - (u-u**m)*(v-v**m)*(w-w**m)) / (m*(m-1)) for m in range(2, 200)) / math.log(2)
print(f"  Verify K3 exact identity: lhs={lhs:.12f}, rhs={rhs:.12f}, diff={abs(lhs-rhs):.2e}")

# Wait: check sign of E_{J3}[K3] - E_{mu^3}[K3] on 1000 random mixtures J3 = sum w_g nu_g^{\otimes 3}!
rng = np.random.default_rng(42)
def E_K3_prod(nu):
    # nu is (probs, vals)
    ps, vs = nu
    us = 1.0 - vs
    # E[h(1-uvw)] - 3 (E[u])^2 E[h(x)]
    # vectorized
    U = us[:, None, None] * us[None, :, None] * us[None, None, :]
    P = ps[:, None, None] * ps[None, :, None] * ps[None, None, :]
    e_h3 = np.sum(P * h(1.0 - U))
    eu = np.sum(ps * us)
    eh = np.sum(ps * h(vs))
    return e_h3 - 3.0 * (eu ** 2) * eh

# Wait: E_{J3}[K3] = sum_g w_g E_{nu_g^3}[K3] = sum_g w_g (E_{nu_g^3}[h(1-uvw)] - 3 u_g^2 H_g)
# While E_{mu^3}[K3] = E_{mu^3}[h(1-uvw)] - 3 u_bar^2 H_bar.
# Wait: compare E_{J3}[K3] vs E_{mu^3}[K3]!
max_diff_k3 = -1e9
min_diff_k3 = 1e9
for _ in range(500):
    G = 3
    wg = rng.dirichlet(np.ones(G))
    vs = rng.uniform(0.01, 0.99, size=4)
    P_mat = rng.dirichlet(np.ones(4), size=G)
    p_bar = wg @ P_mat
    ek3_J = sum(wg[g] * E_K3_prod((P_mat[g], vs)) for g in range(G))
    ek3_ind = E_K3_prod((p_bar, vs))
    diff = ek3_J - ek3_ind # We want ek3_J <= ek3_ind (so diff <= 0) for E_{ind}[h3] >= 3(1-p)^2 H + E_{J3}[K3]!
    max_diff_k3 = max(max_diff_k3, diff)
    min_diff_k3 = min(min_diff_k3, diff)
print(f"  K3 Jensen check (E_J3[K3] - E_mu3[K3]): min={min_diff_k3:+.6e}, max={max_diff_k3:+.6e}")

# Check diagonal K3 bound! If E_{J3}[K3] <= E_{mu^3}[K3] held (or using pure indep_2 + indep_3 + mix_2):
# First check what pure indep_2 + indep_3 + mix_2(theta) can achieve on the diagonal x=y=z!
# Note: E_{mu^2}[h(1-u^2)] = 2(1-p)H + E_{mu^2}[K2], E_{mu^3}[h(1-u^3)] = 3(1-p)^2 H + E_{mu^3}[K3].
# Wait: if we ONLY use indep_2 + indep_3 (NO causal coupling!), that's just Yu/Cambie (0.38271)!
# What if we use lambda2 * indep_2 + lambda3 * indep_3 + (1 - lam2 - lam3) * mix_2(theta)?
# Let's check diagonal optimum of (1-p) from:
#   H >= 2 lam2 (1-p) H + 3 lam3 (1-p)^2 H + E[lam2 K2(x,x) + lam3 K3(x,x,x) + (1-lam2-lam3) h(r_th(x,x))]
# where lam2 K2(x,x) + lam3 K3(x,x,x) + (1-lam2-lam3) h(r_th(x,x)) >= 0 for ALL x!
def test_diag_k23(lam2, lam3):
    if lam2 < 0 or lam3 < 0 or lam2 + lam3 >= 1: return 0.0
    xs = np.linspace(1e-4, 1-1e-4, 2000)
    k2 = h(2*xs - xs**2) - 2*(1-xs)*h(xs)
    k3 = h(1 - (1-xs)**3) - 3*((1-xs)**2)*h(xs)
    # With OPT r*(x,x) = min(0.5, 2x-x^2) if x<0.5 else x -> h(r*(x,x)) = 1 for x in [1-1/sqrt(2), 0.5]
    r_opt = np.where(xs >= 0.5, xs, np.minimum(0.5, 2*xs - xs**2))
    hr = h(r_opt)
    # Check if lam2*k2 + lam3*k3 + (1-lam2-lam3)*hr >= 0 everywhere
    if np.min(lam2*k2 + lam3*k3 + (1-lam2-lam3)*hr) < 0:
        return 0.0
    # Solve 2*lam2*u + 3*lam3*u^2 = 1 for u = 1 - p!
    if lam3 < 1e-12:
        u = 1.0 / (2.0 * lam2)
    else:
        u = (-2*lam2 + math.sqrt(4*lam2**2 + 12*lam3)) / (6*lam3)
    return 1.0 - u

best_c = 0.0
best_l = None
for lam2 in np.linspace(0.0, 0.9, 91):
    for lam3 in np.linspace(0.0, 0.9 - lam2, 91):
        # Binary search scaling of (lam2, lam3) to make min == 0
        c = test_diag_k23(lam2, lam3)
        if c > best_c:
            best_c = c
            best_l = (lam2, lam3)
# Fine optimization over ratio a = lam3 / (lam2 + lam3)
for a in np.linspace(0.0, 1.0, 201):
    xs = np.linspace(1e-4, 1-1e-4, 4000)
    k2 = h(2*xs - xs**2) - 2*(1-xs)*h(xs)
    k3 = h(1 - (1-xs)**3) - 3*((1-xs)**2)*h(xs)
    r_opt = np.where(xs >= 0.5, xs, np.minimum(0.5, 2*xs - xs**2))
    hr = h(r_opt)
    # (1-a)*k2 + a*k3 + rho * hr >= 0 => rho = max( -((1-a)*k2 + a*k3) / hr )
    rho = np.max(-((1-a)*k2 + a*k3) / hr)
    S = 1.0 / (1.0 + rho)
    l2, l3 = S*(1-a), S*a
    u = 1.0/(2*l2) if l3 < 1e-12 else (-2*l2 + math.sqrt(4*l2**2 + 12*l3))/(6*l3)
    c = 1.0 - u
    if c > best_c:
        best_c = c
        best_l = (l2, l3, a, rho)
print(f"  OPTIMAL Diagonal (k=2 + k=3 + OPT) c = {best_c:.9f} at (lam2, lam3, a, rho) = {best_l}")

# Also check pure k=3 + OPT (a = 1):
xs = np.linspace(1e-4, 1-1e-4, 4000)
k3 = h(1 - (1-xs)**3) - 3*((1-xs)**2)*h(xs)
r_opt = np.where(xs >= 0.5, xs, np.minimum(0.5, 2*xs - xs**2))
rho3 = np.max(-k3 / h(r_opt))
l3 = 1.0 / (1.0 + rho3)
c3 = 1.0 - math.sqrt(1.0 / (3.0 * l3))
print(f"  Pure k=3 + OPT diagonal c = {c3:.9f} (rho3={rho3:.6f}, lam3={l3:.6f})")

# ==============================================================================
# TEST 2: Check S_var(pi) + Theorem 42 on REAL UC families and on C_{K,q}!
# ==============================================================================
print("\n=== TEST 2: How big is the discarded S_var in Theorem 42 on real UC families? ===")
def compute_thm42_budget(F_arr, n, theta=0.10604564474):
    # Exact computation of:
    #   H(U), E_{ind}[h(X+Y-XY)], E_{mix}[h(r_th(X,Y))], sum 2(1-p_i)H_i,
    #   E_{J_th}[K2], S_var = E_{ind}[h(X+Y-XY)] - sum 2(1-p_i)H_i - E_{J_th}[K2],
    #   and the effective c_eff achieved!
    N = len(F_arr)
    H_U = math.log2(N)
    lam = 1.0 / (2.0 * (1.0 - 0.3828852599668))
    # Maintain exact distribution of pairs of prefixes (a, b) under mix(theta)!
    # At step i=0: both A and B are in F_arr with weight 1.0.
    # For independent: we just need marginal distribution of X_i!
    pairs_mix = [(F_arr, F_arr, 1.0)]
    groups_ind = [(F_arr, 1.0)]
    sum_2_1mp_H = 0.0
    sum_ind_h = 0.0
    sum_mix_h = 0.0
    sum_J_k2 = 0.0
    sum_F = 0.0
    for i in range(n):
        # Independent marginal of X_i:
        xs_i, ws_i = [], []
        next_ind = []
        p_i = 0.0
        H_i = 0.0
        for G, w in groups_ind:
            xi = float(np.mean(G[:, i]))
            xs_i.append(xi); ws_i.append(w)
            p_i += w * xi
            H_i += w * h_s(xi)
            g0 = G[G[:, i] == 0]
            g1 = G[G[:, i] == 1]
            if len(g0) > 0: next_ind.append((g0, w * (1.0 - xi)))
            if len(g1) > 0: next_ind.append((g1, w * xi))
        groups_ind = next_ind
        sum_2_1mp_H += 2.0 * (1.0 - p_i) * H_i
        xs_arr = np.array(xs_i); ws_arr = np.array(ws_i)
        S_xy = xs_arr[:, None] + xs_arr[None, :] - xs_arr[:, None] * xs_arr[None, :]
        sum_ind_h += float(np.sum((ws_arr[:, None] * ws_arr[None, :]) * h(S_xy)))

        # mix(theta) pairs:
        next_mix = []
        for G1, G2, w in pairs_mix:
            x = float(np.mean(G1[:, i]))
            y = float(np.mean(G2[:, i]))
            s = x + y - x*y
            r = theta * max(x, y) + (1.0 - theta) * s
            k2 = h_s(s) - (1.0 - y)*h_s(x) - (1.0 - x)*h_s(y)
            hr = h_s(r)
            sum_mix_h += w * hr
            sum_J_k2 += w * k2
            sum_F += w * (lam * k2 + (1.0 - lam) * hr)
            # Transition under mix(theta):
            g1_0, g1_1 = G1[G1[:, i] == 0], G1[G1[:, i] == 1]
            g2_0, g2_1 = G2[G2[:, i] == 0], G2[G2[:, i] == 1]
            p00 = theta * min(1-x, 1-y) + (1-theta) * (1-x)*(1-y)
            p11 = theta * min(x, y)     + (1-theta) * x*y
            p10 = theta * max(0.0, x-y) + (1-theta) * x*(1-y)
            p01 = theta * max(0.0, y-x) + (1-theta) * (1-x)*y
            if p00 > 1e-12: next_mix.append((g1_0, g2_0, w * p00))
            if p11 > 1e-12: next_mix.append((g1_1, g2_1, w * p11))
            if p10 > 1e-12: next_mix.append((g1_1, g2_0, w * p10))
            if p01 > 1e-12: next_mix.append((g1_0, g2_1, w * p01))
        # Merge identical pair keys if small? For n<=5 it's tiny (<200 pairs)
        pairs_mix = next_mix
    S_var = sum_ind_h - sum_2_1mp_H - sum_J_k2
    return H_U, sum_2_1mp_H, sum_F, lam * S_var, (H_U - lam*sum_ind_h - (1-lam)*sum_mix_h)

# Test on 3-bit and 4-bit UC families with low p_max!
def uc_closure_arr(gens, n):
    F = set(gens)
    fr = list(F)
    while fr:
        a = fr.pop()
        new = [a | b for b in F if (a | b) not in F]
        F.update(new); fr.extend(new)
    return np.array([[(x >> i) & 1 for i in range(n)] for x in sorted(F)], dtype=np.int8)

for name, gens, n in [
    ("Cube(3)", [0,1,2,4], 3),
    ("Chain(3)", [0,1,3,7], 3),
    ("M3", [0,3,5,6], 3),
    ("N5", [0,2,3,5], 3),
    ("Low-pmax 4-bit (p=0.5)", [0,1,2,4,8], 4),
    ("Non-cube 4-bit (|F|=11)", [0,1,2,12,4], 4),
    ("F_2 (n=4, |F|=11)", [0, 0b0001, 0b0101, 0b1101, 0b0010, 0b1010, 0b1110], 4),
]:
    arr = uc_closure_arr(gens, n)
    pmax = np.max(np.mean(arr, axis=0))
    H_U, s2H, sF, lSvar, dp_kl = compute_thm42_budget(arr, n)
    print(f"  {name:24s} | |F|={len(arr):2d} pmax={pmax:.3f} H={H_U:.3f} | F/H={sF/H_U:+.4f} | lam*Svar/H={lSvar/H_U:+.5f} | (DP+KL)/H={dp_kl/H_U:+.4f}")
