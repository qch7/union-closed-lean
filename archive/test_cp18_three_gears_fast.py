import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x))

c42 = 0.3828852599668

def r_th(x, y, th):
    s = x + y - x * y
    return th * np.maximum(x, y) + (1.0 - th) * s

def solve_adversary(B, mode, restarts=18, seed=42):
    rng = np.random.default_rng(seed)
    best_p = 1.0
    best_sol = None

    def unpack(z):
        q = 1.0 / (1.0 + np.exp(-np.clip(z[0], -15, 15)))
        lw = z[1:1+B]; lw = lw - np.max(lw)
        w = np.exp(lw); w = w / np.sum(w)
        x = 1.0 / (1.0 + np.exp(-np.clip(z[1+B:1+2*B], -15, 15)))
        y = 1.0 / (1.0 + np.exp(-np.clip(z[1+2*B:1+3*B], -15, 15)))
        return q, w, x, y

    thetas1 = [0.0, 0.10604564] if "1th" in mode else [0.0, 0.10604564, 0.3, 0.6, 0.9]
    use_g2_thm42 = "G2_thm42" in mode
    use_g2_full  = "G2_full" in mode
    use_g3       = "G3" in mode

    def eval_viol(q, w, x, y):
        hx = h(x); hy = h(y)
        H0 = float(np.sum(w * hx))
        H1 = float(np.sum(w * hy))
        H  = (1.0 - q) * H0 + q * H1
        ps = (1.0 - q) * x + q * y
        pmax = float(np.max(ps))
        viol = 0.0
        for th in thetas1:
            E_th = float(np.sum(w * (
                (1.0 - q)**2 * h(r_th(x, x, th))
                + 2.0 * q * (1.0 - q) * h(r_th(x, y, th))
                + q**2 * h(r_th(y, y, th))
            )))
            if E_th > H: viol += (E_th - H)
        if use_g2_thm42:
            v0 = float(np.sum(w * (1.0 - x) * hx)) - (1.0 - c42) * H0
            v1 = float(np.sum(w * (1.0 - y) * hy)) - (1.0 - c42) * H1
            if v0 > 0: viol += v0
            if v1 > 0: viol += v1
        elif use_g2_full:
            for th in thetas1:
                E0 = float(np.sum(w * h(r_th(x, x, th))))
                E1 = float(np.sum(w * h(r_th(y, y, th))))
                if E0 > H0: viol += (E0 - H0)
                if E1 > H1: viol += (E1 - H1)
        if use_g3:
            E_cr_ind  = float(np.sum(w * h(x + y - x * y)))
            E_cr_como = float(np.sum(w * h(np.maximum(x, y))))
            if E_cr_ind > H1: viol += (E_cr_ind - H1)
            if E_cr_como > H1: viol += (E_cr_como - H1)
        if H < 0.05: viol += (0.05 - H)
        return pmax, viol, H, H0, H1

    for r in range(restarts):
        z0 = rng.normal(0.0, 1.5, size=1 + 3*B)
        if r == 0 and B >= 2:
            z0 = np.zeros(1 + 3*B)
            z0[0] = -2.0; z0[1+B] = -0.8; z0[1+B+1] = -0.2; z0[1+2*B] = 8.0; z0[1+2*B+1] = -3.0
        def loss(z):
            q, w, x, y = unpack(z)
            pmax, viol, _, _, _ = eval_viol(q, w, x, y)
            return pmax + 200.0 * viol + 5000.0 * (viol ** 2)
        res = minimize(loss, z0, method='BFGS', options={'maxiter': 150})
        res = minimize(loss, res.x, method='Nelder-Mead', options={'maxiter': 1200})
        q, w, x, y = unpack(res.x)
        pmax, viol, H, H0, H1 = eval_viol(q, w, x, y)
        if viol < 1e-6 and pmax < best_p:
            best_p = pmax
            best_sol = (q, w, x, y, H, H0, H1, viol)
    return best_p, best_sol

for mode in [
    "G1_only_1th_noq",
    "G1_only_allth_noq",
    "G1_1th_G2_thm42_noq",
    "G1_1th_G2_thm42_G3_noq",
    "G1_allth_G2_thm42_G3_noq",
    "G1_1th_G2_full_G3_noq",
    "G1_allth_G2_full_G3_noq",
]:
    p_b, sol = solve_adversary(B=3, mode=mode, restarts=16, seed=7)
    if sol:
        q, w, x, y, H, H0, H1, v = sol
        print(f"  {mode:28s} | min p_max = {p_b:.7f} | q={q:.4f} H0={H0:.3f} H1={H1:.3f} | x={np.round(x,3)} y={np.round(y,3)} w={np.round(w,3)}", flush=True)
    else:
        print(f"  {mode:28s} | NO FEASIBLE SOLUTION FOUND", flush=True)
