import numpy as np
from scipy.optimize import linprog, minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# PART 1: EXACT 2D KERNEL LP FOR G(x, y) >= 0 on [0, 1]^2!
#   Find MIN rho = lam2 / lam1 over (rho, alpha >= 0, beta_0 >= 0) for fixed theta,
#   such that for ALL (x, y) in grid^2:
#     K2(x, y) + rho * h(r_th(x, y)) + alpha * 0.5*((x - c42)h(x) + (y - c42)h(y)) >= 0
#   WAIT: check the sign!
#     G2 says: E[(c42 - X) h(X)] <= 0  <=>  E[(X - c42) h(X)] >= 0!
#     Wait: if we have:
#       0 <= E_J[ K2 + rho*h(r_th) + alpha * 0.5*((c42 - X)h(X) + (c42 - Y)h(Y)) ]
#       Wait: E[(c42 - X) h(X)] <= 0!
#       So ADDING alpha*(c42 - x)h(x) (alpha >= 0) makes E_J[G] SMALLER than E_J[K2 + rho*h(r_th)]!
#       Wait: check again!!
#       We want: E_J[K2 + rho*h(r_th)] >= 0 (or >= -alpha * E[(c42 - X)h(X)] >= 0!).
#       Since E[(c42 - X)h(X)] <= 0, we have:
#         E_J[K2 + rho*h(r_th)] >= E_J[K2 + rho*h(r_th) + alpha * 0.5*((c42-X)h(X)+(c42-Y)h(Y))] !
#       WAIT A SECOND!
#       If G(x, y) := K2(x, y) + rho*h(r_th(x, y)) + alpha * 0.5*((c42-x)h(x) + (c42-y)h(y)) >= 0,
#       then:
#         0 <= E_J[G] = E_J[K2] + rho*E_J[h(r_th)] + alpha*E[(c42-X)h(X)]
#                     <= E_J[K2] + rho*E_J[h(r_th)]   (since alpha >= 0 and E[(c42-X)h(X)] <= 0!)
#                     <= (1 - 2(1-p)) H + rho * H!
#       YES!! Look at the sign of (c42 - x)h(x):
#         - For x < c42 (like x = 0.3091, where Theorem 42 was tight!!): (c42 - x)h(x) > 0!!
#           IT ADDS POSITIVE MASS RIGHT AT x = 0.3091 (where K2 was most negative!)!!
#         - For x > c42: (c42 - x)h(x) < 0, where h(r_th) is ALREADY plenty big (or K2 is small)!!
#   HOLD EVERYTHING!! LET'S COMPUTE THIS RIGHT NOW!!
# ==============================================================================
print("=== PART 1: EXACT 2D KERNEL G(x,y) = K2 + rho*h(r_th) + alpha*0.5*((c42-x)h(x)+(c42-y)h(y)) >= 0 ===", flush=True)

grid = np.concatenate([np.linspace(1e-4, 0.02, 20), np.linspace(0.025, 0.975, 160), np.linspace(0.98, 1-1e-4, 20)])
X, Y = np.meshgrid(grid, grid, indexing='ij')
mask = X <= Y
xv = X[mask]; yv = Y[mask]
hx = h(xv); hy = h(yv)
K2 = h(xv + yv - xv * yv) - (1.0 - yv) * hx - (1.0 - xv) * hy
D42 = 0.5 * ((c42 - xv) * hx + (c42 - yv) * hy)

best_c = 0.0
best_params = None
for th in np.linspace(0.0, 0.50, 51):
    hr = h(r_th(xv, yv, th))
    # LP: minimize rho subject to:
    #   -rho * hr - alpha * D42 <= K2,  rho >= 0, alpha >= 0
    A_ub = np.column_stack([-hr, -D42])
    b_ub = K2
    res = linprog([1.0, 0.0], A_ub=A_ub, b_ub=b_ub, bounds=[(0, None), (0, None)], method='highs')
    if res.success:
        rho, alpha = res.x
        c_val = 0.5 * (1.0 - rho)
        if c_val > best_c:
            best_c = c_val
            best_params = (th, rho, alpha)
        if abs(th - 0.10) < 0.005 or abs(th - 0.0) < 0.005 or abs(th - 0.20) < 0.005 or abs(th - 0.30) < 0.005:
            print(f"  th={th:.3f} | rho={rho:.7f} | alpha={alpha:.5f} | c = {c_val:.8f}", flush=True)

th_b, rho_b, alpha_b = best_params
print(f"\n  >>> BEST 1-THETA KERNEL: th={th_b:.4f}, rho={rho_b:.8f}, alpha={alpha_b:.6f} => c = {best_c:.8f} <<<", flush=True)

# ALSO CHECK: What if we ALSO allow a term gamma*(h(x)+h(y))/2 (Wait: that's already absorbed into (1-2(1-p)+rho)*H!
# Wait: what if we allow K2 + sum_j rho_j h(r_{th_j}) + alpha*D42 >= 0 with MULTIPLE thetas?
ths_multi = np.linspace(0.0, 0.90, 19)
A_cols = [-h(r_th(xv, yv, th)) for th in ths_multi] + [-D42]
A_ub = np.column_stack(A_cols)
c_obj = [1.0] * len(ths_multi) + [0.0]
res_m = linprog(c_obj, A_ub=A_ub, b_ub=K2, bounds=[(0, None)] * (len(ths_multi) + 1), method='highs')
if res_m.success:
    rho_tot = float(np.sum(res_m.x[:-1]))
    c_m = 0.5 * (1.0 - rho_tot)
    nz = [(round(ths_multi[i], 3), round(res_m.x[i], 5)) for i in range(len(ths_multi)) if res_m.x[i] > 1e-6]
    print(f"  >>> MULTI-THETA KERNEL: c = {c_m:.8f} | alpha={res_m.x[-1]:.5f} | active thetas={nz} <<<", flush=True)

# ALSO CHECK: What if we DO NOT replace E_{mu x mu}[h(x+y-xy)] using K2, i.e., what if we ALSO
# use beta*(1 - (1-x)(1-y))? No, K2 is the ONLY way to keep J >= mu x mu PSD!
# Wait: what if we ALSO allow the linear term in (1-p) with a DIFFERENT weight than 2*lam1?
# Notice:
#   lam1 * (E_{mu x mu}[h(x+y-xy)] - H) <= 0  =>  lam1 * (2(1-p)H - H + E_J[K2]) <= 0
#   So the ONLY place p appears is 2*lam1*(1-p)H!
#   WAIT: What if we ALSO have gamma * (H - E_J[h(X+Y-XY)])? No, J >= mu x mu doesn't bound h(X+Y-XY) directly, ONLY K2!
#   WAIT A SECOND!! What if we ALSO have delta * (E[(1-X)h(X)] - (1-c42)H) <= 0, AND we add
#   c_add * E_J[(h(X)+h(Y))/2] = c_add * H?!
#   CHECK THAT!!
#     If G(x, y) = K2(x, y) + rho * h(r_th(x, y)) + alpha * D42(x, y) + eta * 0.5*(h(x)+h(y)) >= 0,
#     then 0 <= (1 - 2(1-p) + rho + eta) H  =>  2(1-p) <= 1 + rho + eta  =>  p >= (1 - rho - eta)/2!
#     So eta is equivalent to rho with h(r_th) replaced by (h(x)+h(y))/2 (which is th = 1.0!!)!
#     Wait: let's include th = 1.0 (i.e. (h(x)+h(y))/2) in ths_multi right now!
ths_full = np.concatenate([np.linspace(0.0, 0.95, 20), [1.0]])
A_cols2 = [-h(r_th(xv, yv, th)) if th < 1.0 else -0.5*(hx + hy) for th in ths_full] + [-D42]
res_f = linprog([1.0]*len(ths_full) + [0.0], A_ub=np.column_stack(A_cols2), b_ub=K2,
                bounds=[(0, None)]*(len(ths_full)+1), method='highs')
if res_f.success:
    rho_tot2 = float(np.sum(res_f.x[:-1]))
    c_f = 0.5 * (1.0 - rho_tot2)
    nz2 = [(round(ths_full[i], 3), round(res_f.x[i], 5)) for i in range(len(ths_full)) if res_f.x[i] > 1e-6]
    print(f"  >>> MULTI-THETA + (h(x)+h(y))/2 KERNEL: c = {c_f:.8f} | alpha={res_f.x[-1]:.5f} | active={nz2} <<<", flush=True)
