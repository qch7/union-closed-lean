import math
import numpy as np
import mpmath as mp

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    res = -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, res)

def D_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    res = xc * (1.0 - xc) * np.log2((1.0 - xc) / xc)
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, res)

# 1. Exact 30-digit mpmath computation of Theorem 42 (pure K_2 + mix(theta) AND K_2 + adiag)!
mp.mp.dps = 35
def h_mp(x):
    if x <= 0 or x >= 1:
        return mp.mpf(0)
    return -(x * mp.log(x) + (1 - x) * mp.log(1 - x)) / mp.log(2)

# Find exact max of -K_2(x, x) = 2(1-x)h(x) - h(2x - x^2) on [1 - 1/sqrt(2), 0.5]
# (where h(r_adiag(x,x)) = 1!)
def negK2_diag(x):
    return 2 * (1 - x) * h_mp(x) - h_mp(2*x - x*x)

# Golden section search on [0.293, 0.35]
a, b = mp.mpf('0.295'), mp.mpf('0.330')
gr = (mp.sqrt(5) - 1) / 2
for _ in range(150):
    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)
    if negK2_diag(c1) < negK2_diag(c2):
        a = c1
    else:
        b = c2
x_star = (a + b) / 2
rho_star = negK2_diag(x_star)
c_star = (1 - rho_star) / 2
print("=== 30-digit Exact Theorem 42 Diagonal Ceiling (adiag / OPT) ===")
print("x*   =", mp.nstr(x_star, 25))
print("rho* =", mp.nstr(rho_star, 25))
print("c*   =", mp.nstr(c_star, 25))
# Note: at x*, what theta makes r_theta(x*, x*) = 0.5?
# th * x* + (1 - th) * (2x* - x*^2) = 0.5 => th = (2x* - x*^2 - 0.5) / (x* - x*^2)
th_at_xstar = (2*x_star - x_star**2 - mp.mpf('0.5')) / (x_star - x_star**2)
print("theta making r_th(x*,x*)=0.5:", mp.nstr(th_at_xstar, 20))

# Verify off-diagonal global max of -K_2(x,y) / h(r(x,y)) on a 1000x1000 grid for BOTH mix(th_at_xstar) and adiag!
N = 800
g = np.linspace(1e-5, 1.0 - 1e-5, N)
X, Y = np.meshgrid(g, g, indexing='ij')
negK2 = (1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y) - h_np(X + Y - X * Y)

th_f = float(th_at_xstar)
r_mix = th_f * np.maximum(X, Y) + (1.0 - th_f) * (X + Y - X * Y)
ratio_mix = negK2 / np.maximum(h_np(r_mix), 1e-15)
idx_m = np.unravel_index(np.argmax(ratio_mix), ratio_mix.shape)
print(f"\n800x800 grid check for mix(theta={th_f:.8f}):")
print(f"  max ratio = {ratio_mix[idx_m]:.12f} at ({g[idx_m[0]]:.6f}, {g[idx_m[1]]:.6f})")
print(f"  => c      = {0.5*(1 - ratio_mix[idx_m]):.12f}")

a_vec = np.zeros_like(g)
m = (g > 1.0 - 1.0/math.sqrt(2.0)) & (g < 0.5)
a_vec[m] = np.sqrt(np.clip((2*g[m] - g[m]**2 - 0.5) / (g[m] - g[m]**2), 0.0, 1.0))
a_vec[g >= 0.5] = 1.0
Ax, Ay = np.meshgrid(a_vec, a_vec, indexing='ij')
r_ad = (X + Y - X * Y) - Ax * Ay * (np.minimum(X, Y) - X * Y)
ratio_ad = negK2 / np.maximum(h_np(r_ad), 1e-15)
idx_a = np.unravel_index(np.argmax(ratio_ad), ratio_ad.shape)
print(f"800x800 grid check for Thm40 a_diag:")
print(f"  max ratio = {ratio_ad[idx_a]:.12f} at ({g[idx_a[0]]:.6f}, {g[idx_a[1]]:.6f})")
print(f"  => c      = {0.5*(1 - ratio_ad[idx_a]):.12f}")

# 2. NOW: Theorem 42 + gamma-slack D_pi <= gamma * H(U) (100% UNCONDITIONAL, ZERO Cov_G GAP!!)!
# For any beta >= 0, we have:
#   H(U) >= 2*lam * sum (1-p_i) H_i + sum E_J[ lam*K2 + (1-lam)*h(r) - beta*(D(X)+D(Y))/2 ] + beta * D_pi
# Wait: since D_pi <= gamma * H(U), we want:
#   H(U) + beta * gamma * H(U) >= H(U) + beta * D_pi
# NO! Check sign carefully!
# We have:
#   lam * E_{ind}[h] + (1-lam) * E_J[h(r)] >= 2*lam*(1-p)H + E_J[lam*K2 + (1-lam)*h(r)]
# Add beta * D_pi <= beta * gamma * H(U) to BOTH sides?
# Wait: E[D(X)] = E_J[(D(X)+D(Y))/2].
# So:
#   H(U) + beta * gamma * H(U) >= H(U) + beta * D_pi
#     >= 2*lam * sum (1-p_i) H_i + sum E_J[ lam*K2 + (1-lam)*h(r) + beta*(D(X)+D(Y))/2 ]!!
# YES!! CHECK THAT SIGN!!
# At x=y=0.3087, D(x) = +0.251 > 0, so +beta*(D(X)+D(Y))/2 is POSITIVE and helps cancel lam*K2 < 0!!
# If lam*K2 + (1-lam)*h(r) + beta*(D(X)+D(Y))/2 >= 0 pointwise for ALL (x, y) in [0, 1]^2, then:
#   (1 + beta * gamma) * H(U) >= 2*lam*(1 - p_max) * H(U)
#   => p_max >= 1 - (1 + beta * gamma) / (2 * lam)!!
print("\n=== Theorem 42 + gamma-slack D_pi <= gamma*H (100% ZERO Cov_G GAP!) ===")
N2 = 300
g2 = np.linspace(1e-4, 1.0 - 1e-4, N2)
X2, Y2 = np.meshgrid(g2, g2, indexing='ij')
K2_2 = h_np(X2 + Y2 - X2 * Y2) - (1.0 - Y2) * h_np(X2) - (1.0 - X2) * h_np(Y2)
D_avg = 0.5 * (D_np(X2) + D_np(Y2))

# Precompute a_diag and mix(theta) candidates
a2 = np.zeros_like(g2)
m2 = (g2 > 1.0 - 1.0/math.sqrt(2.0)) & (g2 < 0.5)
a2[m2] = np.sqrt(np.clip((2*g2[m2] - g2[m2]**2 - 0.5)/(g2[m2] - g2[m2]**2), 0.0, 1.0))
a2[g2 >= 0.5] = 1.0
r_ad2 = (X2 + Y2 - X2 * Y2) - np.outer(a2, a2) * (np.minimum(X2, Y2) - X2 * Y2)

r_list = [("adiag", h_np(r_ad2))]
for th in [0.105, 0.25, 0.50, 0.80, 1.0]:
    r_list.append((f"mix({th})", h_np(th * np.maximum(X2, Y2) + (1.0 - th) * (X2 + Y2 - X2 * Y2))))

# Check boundary x -> 1 or y -> 1: D(x) < 0 for x > 0.5!
# So for beta > 0, at (x > 0.5, y = 1): K2=0, h(r)=0, D_avg = D(x)/2 < 0!!
# WAIT A SECOND! CHECK THAT BOUNDARY!!
# At y = 1, x = 0.7: D(0.7) < 0, K2(0.7, 1) = 0, h(r(0.7, 1)) = 0 => lam*K2 + (1-lam)*h(r) + beta*D_avg = beta*D(0.7)/2 < 0!!
# WHOA!! THANK GOD WE CHECKED THAT!!
# Wait: to prevent D(x) < 0 at y = 1 from killing us, we MUST pair D(x) with -(1-y)*h(x) or use Jaw 1 (independent) where we don't have y=1!
# Wait: in Theorem 24 (independent), why didn't y=1 kill us?
# Because in Theorem 24, we wrote:
#   E_{mu x mu}[h(1-uv)] + beta * E[D(X)] = E_{mu x mu}[ h(1-uv) + beta*(D(X)+D(Y))/2 ]!
# Wait: at y = 1, x = 0.7, h(1 - u*0) = h(1) = 0 AND D(0.7) < 0 too!!
# HOW did Theorem 24 avoid y = 1, x = 0.7?!
# Because in Theorem 24 we bounded E_{mu x mu}[h(1-uv)] >= c*(1-p)H - beta*E[D(X)] ONLY for the *single-variable* function,
# OR we wrote (1-y)*D(x)?? No, let's check how Theorem 24 handled x > 0.5!
print("Checking D_avg at (0.7, 0.9999):", float(0.5*(D_np(0.7) + D_np(0.9999))))
