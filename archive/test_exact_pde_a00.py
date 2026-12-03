import math
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def solve_a00_pde(rho, N=100):
    """
    EXACT 2D finite-difference solver for:
      0.5 * x^2(1-x)^2 u_xx + rho * x(1-x)y(1-y) u_xy + 0.5 * y^2(1-y)^2 u_yy = 0
    on [0,1]^2 with u(x,y) = (1-x)(1-y) on boundary!
    Or equivalently solve for Delta = u - (1-x)(1-y) with Delta=0 on boundary:
      L_rho Delta = -rho * x(1-x)y(1-y).
    Interior grid: i, j in 1..N-1, h = 1/N.
    """
    h = 1.0 / N
    M = N - 1
    A = lil_matrix((M * M, M * M), dtype=np.float64)
    b = np.zeros(M * M, dtype=np.float64)
    def idx(i, j): return (i - 1) * M + (j - 1)

    for i in range(1, N):
        x = i * h
        ax = x * (1.0 - x)
        for j in range(1, N):
            y = j * h
            ay = y * (1.0 - y)
            row = idx(i, j)
            c_xx = 0.5 * ax * ax / (h * h)
            c_yy = 0.5 * ay * ay / (h * h)
            c_xy = rho * ax * ay / (4.0 * h * h)
            A[row, row] = -2.0 * (c_xx + c_yy)
            if i > 1:   A[row, idx(i-1, j)] += c_xx
            if i < N-1: A[row, idx(i+1, j)] += c_xx
            if j > 1:   A[row, idx(i, j-1)] += c_yy
            if j < N-1: A[row, idx(i, j+1)] += c_yy
            if i < N-1 and j < N-1: A[row, idx(i+1, j+1)] += c_xy
            if i > 1   and j > 1:   A[row, idx(i-1, j-1)] += c_xy
            if i < N-1 and j > 1:   A[row, idx(i+1, j-1)] -= c_xy
            if i > 1   and j < N-1: A[row, idx(i-1, j+1)] -= c_xy
            b[row] = -rho * ax * ay

    sol = spsolve(A.tocsr(), b)
    Delta = np.zeros((N + 1, N + 1), dtype=np.float64)
    Delta[1:N, 1:N] = sol.reshape((M, M))
    xs = np.linspace(0.0, 1.0, N + 1)
    a00_diag = (1.0 - xs) ** 2 + np.diag(Delta)
    return xs, a00_diag, Delta

print("=== EXACT PDE CHECK OF a00(lam, rho) (Zero MC Noise!) ===", flush=True)
for N in [60, 100]:
    xs, a00_d, _ = solve_a00_pde(0.30, N=N)
    v127 = np.interp(0.127571, xs, a00_d)
    v180 = np.interp(0.18, xs, a00_d)
    print(f"  N={N:3d}, rho=0.30: a00(0.127571)={v127:.6f} (ind={(1-0.127571)**2:.6f}), a00(0.18)={v180:.6f} (ind={0.82**2:.6f})", flush=True)

# Now compute EXACT cont-Moffat threshold for BOTH:
#   (A) F_gamma(x, y) = (1-gamma)*max(x,y) + gamma*min(x+y-xy, max(0.5, max(x,y)))
#   (B) H_rho(x, y)   = min((1-rho)*(x+y-xy) + rho*max(x,y), max(0.5, max(x,y)))
# AND w0*indep + (1-w0)*F !
def F_zclamp_s(x, y, gamma):
    z_lo = max(x, y)
    z_ind = x + y - x * y
    return (1.0 - gamma) * z_lo + gamma * min(z_ind, max(0.5, z_lo))

def H_rho_s(x, y, rho):
    z_lo = max(x, y)
    z_ind = x + y - x * y
    return min((1.0 - rho) * z_ind + rho * z_lo, max(0.5, z_lo))

print("\n=== EXACT PDE THRESHOLDS on cont-Moffat (NO MC noise, 1000x1000 fine grid!) ===", flush=True)
qs = np.linspace(0.15, 0.45, 601)
lams = np.linspace(0.01, 0.45, 881)

for rho in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    gamma = 1.0 - rho
    xs, a00_d, _ = solve_a00_pde(rho, N=100)
    a00 = np.interp(lams, xs, a00_d)

    for label, fn in [("F_gamma", lambda q: F_zclamp_s(q, q, gamma)),
                      ("H_rho  ", lambda q: H_rho_s(q, q, rho))]:
        res_str = []
        for w0 in [0.0, 0.4, 0.5, 0.6]:
            best_p = 1.0
            best_ql = None
            for q in qs:
                hq = h_bin(q)
                hz_i = h_bin(2*q - q*q)
                hz_f = h_bin(fn(q))
                H_A = (1.0 - lams) * hq
                H_i = (1.0 - lams)**2 * hz_i
                H_f = a00 * hz_f
                val = w0 * (H_i - H_A) + (1.0 - w0) * (H_f - H_A)
                hit = val <= 0.0
                if np.any(hit):
                    ps = lams[hit] + (1.0 - lams[hit]) * q
                    i_min = np.argmin(ps)
                    if ps[i_min] < best_p:
                        best_p = float(ps[i_min])
                        best_ql = (round(float(q), 4), round(float(lams[hit][i_min]), 4))
            res_str.append(f"w0={w0:.1f}:{best_p:.6f}{best_ql}")
        print(f"  rho={rho:.2f} {label}: " + " | ".join(res_str), flush=True)
