import numpy as np
from scipy.optimize import linprog

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

xs = np.concatenate([[0.0], np.linspace(1e-4, 1.0 - 1e-4, 2000), [1.0]])
hx = h(xs)
D42 = (c42 - xs) * hx  # constraint: sum mu_i * D42_i <= 0

print("=== EXACT 1D LP AT J = diag(mu): MIN E[X] s.t. E[h(r_th(X,X)) - h(X)] <= 0 & E[(c42-X)h(X)] <= 0 ===", flush=True)
for label, ths in [
    ("th = 0.0 (indep diag)",   [0.0]),
    ("th = 0.10605 (th*)",      [th_star]),
    ("th = 0.50",               [0.50]),
    ("th = 0.90",               [0.90]),
    ("th -> 1- (derivative!)",  [0.9999]),
    ("th = 0.10605 + 0.50",     [th_star, 0.50]),
]:
    # Constraints:
    #   sum mu_i = 1, mu_i >= 0
    #   sum mu_i * h(x_i) >= 0.05  (exclude trivial H=0; wait: normalize by H=1? No, check both!)
    #   sum mu_i * (h(r_th(x_i,x_i)) - h(x_i)) <= 0
    #   sum mu_i * (c42 - x_i)*h(x_i) <= 0
    A_ub = [D42, -hx]
    b_ub = [0.0, -0.05]
    for th in ths:
        A_ub.append(h(r_th(xs, xs, th)) - hx)
        b_ub.append(0.0)
    res = linprog(xs, A_ub=np.vstack(A_ub), b_ub=b_ub,
                  A_eq=np.ones((1, len(xs))), b_eq=[1.0],
                  bounds=(0, 1), method='highs')
    mu = res.x
    nz = np.where(mu > 1e-5)[0]
    H = float(np.dot(mu, hx))
    print(f"  {label:26s} | min p = {res.fun:.8f} | H={H:.4f} | supp={np.round(xs[nz], 5)} w={np.round(mu[nz], 5)}", flush=True)

# ALSO: What if H is NOT constrained >= 0.05, instead minimize p WITH H > 0 (i.e. put mass at x=0!)?
# Wait: if you put mass at x=0 (with H -> 0), then E[X] -> 0 because x=0 has h(0)=0!
# AHA!! THAT'S WHY indep (which kills mass at 0 via 2*r0*rx*h(x)!) IS ESSENTIAL!
# Check the H-WEIGHTED average E[X * h(X)] / E[h(X)] instead (invariant to mass at 0 and 1)!!
print("\n=== CHECK: MIN E[X * h(X)] / E[h(X)] (vs c42 = 0.382885) AT J = diag(mu) ===", flush=True)
print("  (Wait: by G2, E[X*h(X)]/E[h(X)] >= c42 is ALREADY tight at x = c42! What if we drop G2 and ONLY keep th -> 1-?)", flush=True)
# At th -> 1-: h(r_th(x, x)) - h(x) = (1-th) * x(1-x) * h'(x) = (1-th) * D(x)!!
# Wait: D(x) = x(1-x) log2((1-x)/x) <= 0!
Dx = np.where((xs <= 1e-12) | (xs >= 1.0 - 1e-12), 0.0, xs * (1.0 - xs) * np.log2((1.0 - xs) / np.clip(xs, 1e-12, 1.0)))
res_d = linprog(xs * hx, A_ub=Dx[None, :], b_ub=[0.0], A_eq=hx[None, :], b_eq=[1.0], bounds=(0, None), method='highs')
print(f"  J=diag(mu), ONLY E[D(X)] <= 0 (NO G2!): min E[X*h(X)]/E[h(X)] = {res_d.fun:.8f} (EXACT 0.500000?!)", flush=True)
nz = np.where(res_d.x > 1e-5)[0]
print(f"     supp={np.round(xs[nz], 5)}  w*h={np.round((res_d.x * hx)[nz], 5)}", flush=True)

# NOW CHECK: With H >= 0.5 (or WITH indep!), what is the EXACT min of p = E[X] at J = diag(mu) when H is FREE?
# Wait: in our 0.38737 solution, H was 0.9283! Why? Because mass at 0 was killed by indep!
# Let's check exact 1D LP with 2(1-p)H + E_{diag}[K2] <= H (i.e. WITHOUT S_var, ONLY K2!) + mix(th*) + G2!
print("\n=== CHECK (C): WITHOUT S_var (K2 + mix(th*) + G2) AT J = diag(mu), H = 1 normalized! ===", flush=True)
# Normalize by H = E[h(X)] = 1 (so mu >= 0, sum mu_i h(x_i) = 1, and sum mu_i = 1/H >= 1!)
# Wait: minimizing p = (sum mu_i x_i) / (sum mu_i) is a linear-fractional program!
# Even simpler: fix target p_0, check if there exists mu >= 0 with:
#   sum mu_i = 1, sum mu_i h(x_i) >= 0.05
#   sum mu_i x_i <= p_0
#   sum mu_i * (K2(x_i, x_i) + (1 - 2*p_0)*h(x_i)) <= 0  (Wait: 2(1-p_0)H - H + E_diag[K2] <= 0!)
#   sum mu_i * (h(r_th*(x_i, x_i)) - h(x_i)) <= 0
#   sum mu_i * (c42 - x_i) h(x_i) <= 0
K2_diag = h(2*xs - xs*xs) - 2*(1 - xs)*hx
Mth_diag = h(r_th(xs, xs, th_star)) - hx
lo, hi = 0.0, 0.5
for _ in range(30):
    mid = 0.5 * (lo + hi)
    # Check feasibility for p <= mid
    A_ub = np.vstack([
        xs,
        -hx,
        K2_diag + (1.0 - 2.0 * mid) * hx,
        Mth_diag,
        D42,
    ])
    b_ub = [mid, -0.05, 0.0, 0.0, 0.0]
    res = linprog(np.zeros(len(xs)), A_ub=A_ub, b_ub=b_ub,
                  A_eq=np.ones((1, len(xs))), b_eq=[1.0],
                  bounds=(0, 1), method='highs')
    if res.success:
        hi = mid
    else:
        lo = mid
print(f"  Check (C) [J=diag(mu), K2(no S_var) + mix(th*) + G2]: min p = {hi:.8f} (with H>=0.05!)", flush=True)
# Find the attaining mu at mid = hi + 1e-6:
mid = hi + 1e-6
A_ub = np.vstack([xs, -hx, K2_diag + (1.0 - 2.0 * mid) * hx, Mth_diag, D42])
res = linprog(xs, A_ub=A_ub, b_ub=[mid, -0.05, 0.0, 0.0, 0.0],
              A_eq=np.ones((1, len(xs))), b_eq=[1.0], bounds=(0, 1), method='highs')
nz = np.where(res.x > 1e-5)[0]
print(f"     H={float(np.dot(res.x, hx)):.4f} | supp={np.round(xs[nz], 5)} w={np.round(res.x[nz], 5)}", flush=True)
