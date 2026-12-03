import math
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def solve_a00_pde(rho, N=100):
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
    return xs, (1.0 - xs)**2 + np.diag(Delta)

print("=== TEST OF THE SIGN-FLIPPED PARITY-PREFIX KILLER ATTACK!! ===", flush=True)
q_m = 1.0 - 1.0 / math.sqrt(2.0)
lam_m = 1.0 - h_bin(q_m)
print(f"Moffat point: q={q_m:.6f}, lam={lam_m:.6f}, p={lam_m+(1-lam_m)*q_m:.6f}, (1-lam)^2={(1-lam_m)**2:.6f}", flush=True)

for rho in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 0.90]:
    xs, a_pos = solve_a00_pde(+rho, N=100)
    _,  a_neg = solve_a00_pde(-rho, N=100)
    a_avg = 0.5 * (a_pos + a_neg)
    vp = np.interp(lam_m, xs, a_pos)
    vn = np.interp(lam_m, xs, a_neg)
    va = np.interp(lam_m, xs, a_avg)
    ind = (1.0 - lam_m)**2
    # Check H_rho at Moffat point!
    z_qq = min((1.0 - rho) * (2*q_m - q_m**2) + rho * q_m, 0.5)
    hz = h_bin(z_qq)
    gain_Hrho = va * hz - (1.0 - lam_m) * h_bin(q_m)
    # Check pure F_zclamp (gamma=1-rho) at Moffat point!
    z_fg = (1.0 - rho) * 0.5 + rho * q_m
    gain_Fg = va * h_bin(z_fg) - (1.0 - lam_m) * h_bin(q_m)
    print(f"  rho={rho:.2f}: a(+rho)={vp:.6f}, a(-rho)={vn:.6f}, avg={va:.6f} (avg-ind={va-ind:+.6f}) | H_rho gain={gain_Hrho:+.6f}, F_g gain={gain_Fg:+.6f}", flush=True)

# ALSO scan over ALL (q, lam) to find the EXACT threshold of H_rho under the sign-flipped parity prefix!
print("\n=== EXACT THRESHOLD UNDER SIGN-FLIPPED PARITY PREFIX! ===", flush=True)
qs = np.linspace(0.20, 0.38, 361)
lams = np.linspace(0.05, 0.30, 501)
for rho in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.70, 0.90]:
    xs, a_pos = solve_a00_pde(+rho, N=100)
    _,  a_neg = solve_a00_pde(-rho, N=100)
    a_avg = np.interp(lams, xs, 0.5 * (a_pos + a_neg))
    best_p = 1.0
    best_ql = None
    for q in qs:
        hq = h_bin(q)
        z_qq = min((1.0 - rho) * (2*q - q*q) + rho * q, max(0.5, q))
        hz = h_bin(z_qq)
        hit = (a_avg * hz) <= (1.0 - lams) * hq
        if np.any(hit):
            ps = lams[hit] + (1.0 - lams[hit]) * q
            im = np.argmin(ps)
            if ps[im] < best_p:
                best_p = float(ps[im])
                best_ql = (round(float(q), 4), round(float(lams[hit][im]), 4))
    print(f"  Sign-flipped H_rho (rho={rho:.2f}): ALONE p_crit = {best_p:.6f} at {best_ql}  (Moffat = 0.383099)", flush=True)
