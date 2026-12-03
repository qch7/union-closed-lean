import math
import numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

N = 500
g = np.linspace(1e-4, 1.0 - 1e-4, N)
X, Y = np.meshgrid(g, g, indexing='ij')
num = (1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y) - h_np(X + Y - X * Y)
print("Min of numerator -K_2(x,y):", num.min())

# 1. Sweep theta for mix(theta): r(x, y) = theta * max(x, y) + (1 - theta) * (x + y - xy)
best_c = 0.0
best_th = 0.0
for th in np.linspace(0.0, 0.3, 61):
    r = th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y)
    den = h_np(r)
    ratio = num / np.maximum(den, 1e-15)
    rho = float(np.max(ratio))
    c = 0.5 * (1.0 - rho)
    if c > best_c:
        best_c = c
        best_th = th
    if th in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3] or abs(th - 0.025) < 1e-6:
        idx = np.unravel_index(np.argmax(ratio), ratio.shape)
        print(f"theta={th:.4f}: rho={rho:.8f}, c={c:.8f} at (x={g[idx[0]]:.4f}, y={g[idx[1]]:.4f})")

print(f"\nBest mix(theta): theta={best_th:.4f}, c={best_c:.8f} (Boppana = {(3-math.sqrt(5))/2:.8f})")

# Fine search around best_th
for th in np.linspace(max(0.0, best_th - 0.02), min(1.0, best_th + 0.02), 41):
    r = th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y)
    rho = float(np.max(num / np.maximum(h_np(r), 1e-15)))
    c = 0.5 * (1.0 - rho)
    if c > best_c:
        best_c = c
        best_th = th
print(f"Fine best mix(theta): theta={best_th:.5f}, c={best_c:.8f}")

# 2. WAIT A SECOND! What about Theorem 40 adaptive a(x) in [0, 1]?!
# r_a(x, y) = x + y - xy - a(x) * a(y) * (min(x, y) - xy)
# Notice: on the diagonal x = y, we want r_a(x, x) as close to 0.5 as possible!
# If x + x - x^2 > 0.5 (i.e. x > 1 - 1/sqrt(2) = 0.29289), we want a(x) > 0 to pull r_a(x,x) DOWN toward 0.5!
# If x < 0.29289, x + x - x^2 < 0.5, so we want a(x) = 0 (keep r = x+y-xy, don't pull it DOWN away from 0.5!)!
# WHOA!! TEST a(x) = 0 for x <= x0, and a(x) > 0 for x > x0!!
print("\n--- Testing Theorem 40 adaptive a(x) (conditionally i.i.d.!) ---")
# Optimal diagonal a_diag(x):
# 2x - x^2 - a^2 (x - x^2) = 0.5 => a^2 = (2x - x^2 - 0.5) / (x - x^2), clipped to [0, 1]
a_diag = np.zeros_like(g)
mask = (g > 1.0 - 1.0/math.sqrt(2.0)) & (g < 0.5)
a_diag[mask] = np.sqrt(np.clip((2*g[mask] - g[mask]**2 - 0.5) / (g[mask] - g[mask]**2), 0.0, 1.0))
a_diag[g >= 0.5] = 1.0

for scale in [0.2, 0.4, 0.6, 0.8, 1.0]:
    a = scale * a_diag
    A_x, A_y = np.meshgrid(a, a, indexing='ij')
    r = (X + Y - X * Y) - A_x * A_y * (np.minimum(X, Y) - X * Y)
    ratio = num / np.maximum(h_np(r), 1e-15)
    rho = float(np.max(ratio))
    c = 0.5 * (1.0 - rho)
    idx = np.unravel_index(np.argmax(ratio), ratio.shape)
    print(f"scale={scale:.2f} * a_diag: rho={rho:.8f}, c={c:.8f} at (x={g[idx[0]]:.4f}, y={g[idx[1]]:.4f})")

# 3. WAIT A SECOND! What about COUNTERMONOTONIC / ANTI-COMONOTONIC / GENERAL SHARED RANDOMNESS?!
# Wait: for a(x) in [-1, 1], is r_a(x,y) = x + y - xy - a(x)a(y)(min(x,y)-xy) ALWAYS achievable by a conditionally i.i.d. coupling?
# Wait: for x < 0.29289, can a conditionally i.i.d. coupling make r(x, y) LARGER than x + y - xy?!
# NO! Because for conditionally i.i.d. (A, B) given G:
# P(A=0, B=0) = E_G[P(A=0|G)^2] >= (E_G[P(A=0|G)])^2 = (1-x)(1-y) when x=y!
# Wait: when x != y, P(A=0, B=0) = E_G[(1-p_G(x))(1-p_G(y))] CAN be LESS than (1-x)(1-y) if p_G(x) and p_G(y) are negatively correlated!
# Specifically, with shared Z ~ Unif[0,1]:
# If x < x0, set A = 1_{Z < x}; if x >= x0, set A = 1_{1-Z < x}!!
# CHECK THAT!! Still 100% conditionally i.i.d. given Z!!
# Let's test!
print("\n--- Testing sign-flipped shared-Z conditionally i.i.d. coupling! ---")
# For x in S_+, A = 1_{Z < x} (so P(A=0|Z) = 1_{Z >= x});
# For x in S_-, A = 1_{1-Z < x} = 1_{Z > 1-x} (so P(A=0|Z) = 1_{Z <= 1-x}).
# Wait: for x, y in same group: P(A=1 or B=1) = max(x, y).
# For x in S_+, y in S_-: P(A=0, B=0) = P(Z >= x and Z <= 1-y) = max(0, 1 - x - y) => r(x, y) = min(1, x + y)!!
# And with probability theta we use this shared Z, else independent!!
for x_cut in [0.15, 0.20, 0.25, 0.2929, 0.35]:
    best_c2 = 0.0
    best_t2 = 0.0
    s_x = X < x_cut
    s_y = Y < x_cut
    same = (s_x == s_y)
    r_shared = np.where(same, np.maximum(X, Y), np.minimum(1.0, X + Y))
    for th in np.linspace(0.0, 0.5, 51):
        r = th * r_shared + (1.0 - th) * (X + Y - X * Y)
        rho = float(np.max(num / np.maximum(h_np(r), 1e-15)))
        c = 0.5 * (1.0 - rho)
        if c > best_c2:
            best_c2 = c
            best_t2 = th
    print(f"x_cut={x_cut:.4f}: best theta={best_t2:.4f}, c={best_c2:.8f}")

# 4. WAIT A SECOND! What is the ABSOLUTE CEILING if r(x, y) = OPT(x, y) = clip(0.5, max(x,y), min(1, x+y))?
r_opt = np.clip(0.5, np.maximum(X, Y), np.minimum(1.0, X + Y))
rho_opt = float(np.max(num / np.maximum(h_np(r_opt), 1e-15)))
idx = np.unravel_index(np.argmax(num / np.maximum(h_np(r_opt), 1e-15)), X.shape)
print(f"\nOPT ceiling (if r=r* were cond-iid): rho={rho_opt:.8f}, c={0.5*(1-rho_opt):.8f} at (x={g[idx[0]]:.4f}, y={g[idx[1]]:.4f})")
