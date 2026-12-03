import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x))

# ==============================================================================
# ASYMPTOTIC 2-FIBER, B-BLOCK ADVERSARY TEST FOR THE THREE PROVED GEARS:
#   A family F splits on fiber bit S (P(S=1) = q, P(S=0) = 1 - q) into two UC fibers F0, F1.
#   There are B coordinate blocks of relative sizes w_1, ..., w_B >= 0 (sum w_b = 1).
#   On block b:
#     - in Fiber 0 (weight 1-q): bits are i.i.d. Bern(x_b)  (x_b in [0, 1])
#     - in Fiber 1 (weight q):   bits are i.i.d. Bern(y_b)  (y_b in [0, 1])
#   (Note: this generalizes C_{K,q}, Attempt 3 with compensating Block B, AND arbitrary
#    non-monotone blocks! We even allow decoupled J = mu x mu for Gear 1 — WORST CASE!)
#
#   Check ALL THREE ALREADY-PROVED ALL-n GEARS:
#     Entropies per bit:
#       H0 = sum_b w_b h(x_b),   H1 = sum_b w_b h(y_b),   H = (1-q) H0 + q H1
#     Marginals:
#       p_b = (1-q) x_b + q y_b,   p_max = max(q, max_b p_b)
#
#     GEAR 1 (Global Indep + mix(th*) <= H, WORST-CASE decoupled J_0 = mu x mu!!):
#       Indep: sum_b w_b [ (1-q)^2 h(2x_b - x_b^2) + 2q(1-q) h(x_b + y_b - x_b y_b) + q^2 h(2y_b - y_b^2) ] <= H
#       Mix(th): for th in thetas_gear1:
#         sum_b w_b [ (1-q)^2 h(r_th(x_b,x_b)) + 2q(1-q) h(r_th(x_b,y_b)) + q^2 h(r_th(y_b,y_b)) ] <= H
#
#     GEAR 2 (Fiber Theorem 42 on F0 AND F1!!):
#       On F0: sum_b w_b (1 - x_b) h(x_b) <= (1 - c42) H0   (AND even stronger: Gear 1 on F0!)
#       On F1: sum_b w_b (1 - y_b) h(y_b) <= (1 - c42) H1   (AND even stronger: Gear 1 on F1!)
#
#     GEAR 3 (Cross-Fiber Theorem 35: F0 U F1 <= F1!!):
#       Indep cross-union: sum_b w_b h(x_b + y_b - x_b y_b) <= H1
#       Como  cross-union: sum_b w_b h(max(x_b, y_b))       <= H1
#       (AND mix(th) cross-union: sum_b w_b h(r_th(x_b, y_b)) <= H1!)
#
#   LET'S OPTIMIZE OVER ALL (q, w_1..w_B, x_1..x_B, y_1..y_B) TO TRY TO BREAK THIS!!
# ==============================================================================

c42 = 0.3828852599668

def r_th(x, y, th):
    s = x + y - x * y
    return th * np.maximum(x, y) + (1.0 - th) * s

def solve_adversary(B, mode, restarts=40, seed=42):
    rng = np.random.default_rng(seed)
    best_p = 1.0
    best_sol = None

    # Variables: [logit_q, logits_w (B), logits_x (B), logits_y (B)] -> 1 + 3*B vars
    def unpack(z):
        q = 1.0 / (1.0 + np.exp(-np.clip(z[0], -15, 15)))
        lw = z[1:1+B]
        lw = lw - np.max(lw)
        w = np.exp(lw); w = w / np.sum(w)
        x = 1.0 / (1.0 + np.exp(-np.clip(z[1+B:1+2*B], -15, 15)))
        y = 1.0 / (1.0 + np.exp(-np.clip(z[1+2*B:1+3*B], -15, 15)))
        return q, w, x, y

    def eval_viol(q, w, x, y):
        H0 = np.sum(w * h(x))
        H1 = np.sum(w * h(y))
        H  = (1.0 - q) * H0 + q * H1
        ps = (1.0 - q) * x + q * y
        pmax = max(q, float(np.max(ps))) # Wait: can S be hidden behind d hash bits so p_S doesn't count?
        # LET'S TEST BOTH: WITH p_S = q counted AND WITHOUT q counted (hash-hidden S)!!
        if "noq" in mode:
            pmax = float(np.max(ps))

        viol = 0.0
        # Gear 1 (decoupled worst-case J = mu x mu):
        thetas1 = [0.0, 0.10604564] if "1th" in mode else [0.0, 0.10604564, 0.3, 0.6, 0.9]
        for th in thetas1:
            E_th = np.sum(w * (
                (1.0 - q)**2 * h(r_th(x, x, th))
                + 2.0 * q * (1.0 - q) * h(r_th(x, y, th))
                + q**2 * h(r_th(y, y, th))
            ))
            viol += max(0.0, E_th - H)

        # Gear 2 (Fiber constraints on F0 and F1):
        if "G2_thm42" in mode:
            # ONLY Theorem 42 linear bound on F0 and F1
            v0 = np.sum(w * (1.0 - x) * h(x)) - (1.0 - c42) * H0
            v1 = np.sum(w * (1.0 - y) * h(y)) - (1.0 - c42) * H1
            viol += max(0.0, v0) + max(0.0, v1)
        elif "G2_full" in mode:
            # Full indep + mix(th) on F0 and F1
            for th in thetas1:
                E0 = np.sum(w * h(r_th(x, x, th)))
                E1 = np.sum(w * h(r_th(y, y, th)))
                viol += max(0.0, E0 - H0) + max(0.0, E1 - H1)

        # Gear 3 (Cross-Fiber F0 U F1 <= F1):
        if "G3" in mode:
            E_cr_ind  = np.sum(w * h(x + y - x * y))
            E_cr_como = np.sum(w * h(np.maximum(x, y)))
            viol += max(0.0, E_cr_ind - H1) + max(0.0, E_cr_como - H1)
            if "full" in mode:
                for th in [0.10604564, 0.5]:
                    E_cr_m = np.sum(w * h(r_th(x, y, th)))
                    viol += max(0.0, E_cr_m - H1)

        # Non-degeneracy: H > 0.05
        viol += max(0.0, 0.05 - H)
        return pmax, viol, H, H0, H1

    for r in range(restarts):
        z0 = rng.normal(0.0, 1.8, size=1 + 3*B)
        # Seed some near the classic C_{K,q} + compensating block
        if r == 0 and B >= 2:
            z0 = np.zeros(1 + 3*B)
            z0[0] = -2.0 # q ~ 0.12
            z0[1+B] = -0.8; z0[1+B+1] = -0.2 # x ~ 0.31, 0.45
            z0[1+2*B] = 8.0; z0[1+2*B+1] = -3.0 # y ~ 1.0, 0.05
        def loss(z):
            q, w, x, y = unpack(z)
            pmax, viol, _, _, _ = eval_viol(q, w, x, y)
            return pmax + 200.0 * viol + 5000.0 * (viol ** 2)
        res = minimize(loss, z0, method='Nelder-Mead', options={'maxiter': 2500, 'xatol': 1e-6, 'fatol': 1e-8})
        res = minimize(loss, res.x, method='Powell', options={'maxiter': 800, 'ftol': 1e-9})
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
    p_b, sol = solve_adversary(B=3, mode=mode, restarts=35, seed=7)
    if sol:
        q, w, x, y, H, H0, H1, v = sol
        print(f"  {mode:28s} | min p_max = {p_b:.7f} | q={q:.4f} H0={H0:.3f} H1={H1:.3f} | x={np.round(x,3)} y={np.round(y,3)} w={np.round(w,3)}")
    else:
        print(f"  {mode:28s} | NO FEASIBLE SOLUTION FOUND")
