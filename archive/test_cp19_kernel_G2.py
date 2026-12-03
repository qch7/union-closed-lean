import numpy as np
from scipy.optimize import linprog

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# EXACT CORRECTED 2D KERNEL LP!!
#   Inequalities available (all <= 0):
#     (I1) indep:       2(1-p)H - H + E_J[K2] <= 0           (coeff lam1 = 1)
#     (I2) mix(th_j):   E_J[ h(r_{th_j}) - (h(x)+h(y))/2 ] <= 0  (coeff lam2_j >= 0!)
#     (I3) G2 (noCovG): E_J[ ((c42-x)h(x)+(c42-y)h(y))/2 ] <= 0  (coeff alpha >= 0!)
#
#   Pointwise kernel condition on [0, 1]^2:
#     G(x, y) := K2(x, y)
#              + sum_j lam2_j * (h(r_{th_j}(x, y)) - 0.5*(h(x)+h(y)))
#              + alpha * 0.5*((c42-x)h(x) + (c42-y)h(y))
#              + eta * 0.5*(h(x)+h(y))  >=  0   for all (x, y) in [0, 1]^2!
#
#   Then: 0 <= E_J[G] <= (1 - 2(1-p)) H + 0 + 0 + eta H
#     =>  2(1 - p) <= 1 + eta  =>  p >= (1 - eta) / 2 !!
#   (Note: eta can even be NEGATIVE if p > 0.5, so eta is UNBOUNDED!)
# ==============================================================================

grid = np.concatenate([
    np.linspace(1e-5, 0.01, 20),
    np.linspace(0.015, 0.985, 180),
    np.linspace(0.99, 1.0 - 1e-5, 20),
])
X, Y = np.meshgrid(grid, grid, indexing='ij')
mask = X <= Y
xv = X[mask]; yv = Y[mask]
hx = h(xv); hy = h(yv)
Havg = 0.5 * (hx + hy)
K2 = h(xv + yv - xv * yv) - (1.0 - yv) * hx - (1.0 - xv) * hy
D42 = 0.5 * ((c42 - xv) * hx + (c42 - yv) * hy)

print("=== CORRECTED 2D KERNEL LP: G(x,y) = K2 + lam2*(h(r_th)-Havg) + alpha*D42 + eta*Havg >= 0 ===", flush=True)
print("  (Notice: lam2 >= 0 is FREE, eta is FREE!)", flush=True)

# 1) Single theta sweep!
best_c = 0.0; best_p = None
for th in [0.0, 0.05, 0.10604564474, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90, 0.99]:
    Mth = h(r_th(xv, yv, th)) - Havg
    # Minimize eta s.t. -eta*Havg - lam2*Mth - alpha*D42 <= K2,  lam2>=0, alpha>=0
    A_ub = np.column_stack([-Havg, -Mth, -D42])
    res = linprog([1.0, 0.0, 0.0], A_ub=A_ub, b_ub=K2,
                  bounds=[(None, None), (0, None), (0, None)], method='highs')
    if res.success:
        eta, lam2, alpha = res.x
        c_val = 0.5 * (1.0 - eta)
        print(f"  th={th:.5f} | eta={eta:+.7f} | lam2={lam2:.5f} | alpha={alpha:.5f} | c = {c_val:.8f}", flush=True)
        if c_val > best_c:
            best_c = c_val; best_p = (th, eta, lam2, alpha)

# 2) Also test WITHOUT K2 (lam1 = 0, just testing if G1b + G2 alone is even feasible? Wait: without lam1, p doesn't appear!)
# 3) Multi-theta sweep!
ths_m = [0.0, 0.05, 0.10604564474, 0.20, 0.35, 0.50, 0.70, 0.90, 0.98]
cols = [-Havg] + [-(h(r_th(xv, yv, th)) - Havg) for th in ths_m] + [-D42]
res_m = linprog([1.0] + [0.0]*(len(ths_m)+1), A_ub=np.column_stack(cols), b_ub=K2,
                bounds=[(None, None)] + [(0, None)]*(len(ths_m)+1), method='highs')
if res_m.success:
    eta = res_m.x[0]; alpha = res_m.x[-1]
    c_m = 0.5 * (1.0 - eta)
    nz = [(ths_m[i], round(res_m.x[1+i], 5)) for i in range(len(ths_m)) if res_m.x[1+i] > 1e-5]
    print(f"\n  >>> MULTI-THETA CORRECTED KERNEL: c = {c_m:.8f} | alpha={alpha:.5f} | active lam2={nz} <<<", flush=True)

# 4) CHECK WHAT HAPPENS IF WE REPLACE D42 BY DIRECT LINEAR p:
#    Wait: what if we test E[(X - c_new) * h(X)] >= 0 vs E[X] >= c_new?
#    Wait: in the formula above, what if we ONLY use G2 with c_val ITERATED (fixed point c_{t+1} = F(c_t))?!
print("\n=== FIXED-POINT ITERATION c_{t+1} = F(c_t) WITH th = 0.10604564 AND th = 0.90 ===", flush=True)
for th_iter in [0.10604564474, 0.50, 0.95]:
    c_cur = c42
    Mth = h(r_th(xv, yv, th_iter)) - Havg
    hist = [round(c_cur, 7)]
    for it in range(6):
        Dc = 0.5 * ((c_cur - xv) * hx + (c_cur - yv) * hy)
        A_ub = np.column_stack([-Havg, -Mth, -Dc])
        res = linprog([1.0, 0.0, 0.0], A_ub=A_ub, b_ub=K2,
                      bounds=[(None, None), (0, None), (0, None)], method='highs')
        c_cur = 0.5 * (1.0 - res.x[0])
        hist.append(round(c_cur, 7))
    print(f"  th={th_iter:.5f} | fixed-point iter: {hist}", flush=True)
