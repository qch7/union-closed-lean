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

# ==============================================================================
# PART 1: RUTHLESSLY TRY TO BREAK GEARS 1 + 2 + 3 WITH B = 3, 4, 5 BLOCKS!
#   Explicitly seed right at the Block 1 (0.31, 1.0) + Block 2 (0.45, 0.25) + Block 3 (0.35, 0.55)
#   AND also test random restarts with SLSQP / L-BFGS-B / Powell!
# ==============================================================================
print("=== PART 1: Ruthless 3..5-Block Attack on Gears 1 + 2 + 3 ===", flush=True)

def attack_3gears(B, g2_mode="thm42", g1_thetas=(0.0, 0.10604564), g3_on=True, restarts=25):
    rng = np.random.default_rng(123)
    best_p = 1.0
    best_sol = None

    def unpack(z):
        q = 1.0 / (1.0 + np.exp(-np.clip(z[0], -12, 12)))
        lw = z[1:1+B]; lw = lw - np.max(lw)
        w = np.exp(lw); w = w / np.sum(w)
        x = 1.0 / (1.0 + np.exp(-np.clip(z[1+B:1+2*B], -12, 12)))
        y = 1.0 / (1.0 + np.exp(-np.clip(z[1+2*B:1+3*B], -12, 12)))
        return q, w, x, y

    def eval_v(q, w, x, y):
        hx = h(x); hy = h(y)
        H0 = float(np.sum(w * hx))
        H1 = float(np.sum(w * hy))
        H  = (1.0 - q) * H0 + q * H1
        ps = (1.0 - q) * x + q * y
        pmax = float(np.max(ps))
        viol = 0.0
        # Gear 1: Global decoupled indep + mix(th)
        for th in g1_thetas:
            E_th = float(np.sum(w * (
                (1.0 - q)**2 * h(r_th(x, x, th))
                + 2.0 * q * (1.0 - q) * h(r_th(x, y, th))
                + q**2 * h(r_th(y, y, th))
            )))
            if E_th > H: viol += (E_th - H)
        # Gear 2: Fiber constraints on F0 and F1
        if g2_mode == "thm42":
            v0 = float(np.sum(w * (1.0 - x) * hx)) - (1.0 - c42) * H0
            v1 = float(np.sum(w * (1.0 - y) * hy)) - (1.0 - c42) * H1
            if v0 > 0: viol += v0
            if v1 > 0: viol += v1
        elif g2_mode == "full":
            for th in g1_thetas:
                E0 = float(np.sum(w * h(r_th(x, x, th))))
                E1 = float(np.sum(w * h(r_th(y, y, th))))
                if E0 > H0: viol += (E0 - H0)
                if E1 > H1: viol += (E1 - H1)
        # Gear 3: Cross-fiber F0 U F1 <= F1 (indep + como + mix(th*))
        if g3_on:
            for val in [
                float(np.sum(w * h(x + y - x * y))),
                float(np.sum(w * h(np.maximum(x, y)))),
                float(np.sum(w * h(r_th(x, y, 0.10604564)))),
            ]:
                if val > H1: viol += (val - H1)
        if H < 0.05: viol += (0.05 - H)
        return pmax, viol, H, H0, H1

    def logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1.0 - p))

    for r in range(restarts):
        if r == 0 and B >= 3:
            # Explicit evil seed: Block 1 (0.31, 1.0), Block 2 (0.45, 0.20), Block 3 (0.34, 0.60)
            xs0 = [0.31, 0.45, 0.34] + [0.38]*(B-3)
            ys0 = [0.99, 0.20, 0.60] + [0.38]*(B-3)
            z0 = np.concatenate([[logit(0.15)], np.zeros(B), logit(xs0), logit(ys0)])
        elif r == 1 and B >= 2:
            # 2-block evil seed: Block 1 (0.31, 1.0), Block 2 (0.42, 0.05)
            xs0 = [0.31, 0.42] + [0.38]*(B-2)
            ys0 = [0.99, 0.05] + [0.38]*(B-2)
            z0 = np.concatenate([[logit(0.12)], np.zeros(B), logit(xs0), logit(ys0)])
        elif r == 2 and B >= 3:
            # Low-q evil seed: q=0.25, Block 1 (0.20, 0.95), Block 2 (0.48, 0.08), Block 3 (0.30, 0.62)
            xs0 = [0.20, 0.48, 0.30] + [0.38]*(B-3)
            ys0 = [0.95, 0.08, 0.62] + [0.38]*(B-3)
            z0 = np.concatenate([[logit(0.25)], np.zeros(B), logit(xs0), logit(ys0)])
        else:
            z0 = rng.normal(0.0, 1.5, size=1 + 3*B)

        def loss(z):
            q, w, x, y = unpack(z)
            pmax, viol, _, _, _ = eval_v(q, w, x, y)
            return pmax + 300.0 * viol + 10000.0 * (viol ** 2)

        res = minimize(loss, z0, method='Powell', options={'maxiter': 250, 'ftol': 1e-8})
        q, w, x, y = unpack(res.x)
        pmax, viol, H, H0, H1 = eval_v(q, w, x, y)
        if viol < 1e-6 and pmax < best_p:
            best_p = pmax
            best_sol = (q, w, x, y, H, H0, H1, viol)
    return best_p, best_sol

for label, g2, ths, g3 in [
    ("G1(1th)+G2(thm42) NO G3",      "thm42", (0.0, 0.10604564), False),
    ("G1(1th)+G2(thm42)+G3",         "thm42", (0.0, 0.10604564), True),
    ("G1(allth)+G2(thm42)+G3",       "thm42", (0.0, 0.10604564, 0.3, 0.6, 0.9), True),
    ("G1(1th)+G2(full)+G3",          "full",  (0.0, 0.10604564), True),
    ("G1(allth)+G2(full)+G3",        "full",  (0.0, 0.10604564, 0.3, 0.6, 0.9), True),
]:
    p_b, sol = attack_3gears(B=4, g2_mode=g2, g1_thetas=ths, g3_on=g3, restarts=15)
    if sol:
        q, w, x, y, H, H0, H1, v = sol
        print(f"  {label:28s} | min pmax = {p_b:.7f} | q={q:.4f} H0={H0:.3f} H1={H1:.3f}", flush=True)
        print(f"     w={np.round(w,3)}  x={np.round(x,3)}  y={np.round(y,3)}", flush=True)
    else:
        print(f"  {label:28s} | NO FEASIBLE", flush=True)
