import numpy as np
from scipy.optimize import linprog, minimize

def h(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x)))

c42 = 0.3828852599668

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# TEST A: Exact global optimization over mu supported on {0} U [c42, 1]
#   (any number of atoms!) subject to Gear 1: E_th[h(r_th(X, Y))] <= E[h(X)]
#   Wait: this is a quadratic constraint in mu, so let's test:
#   (A1) Exact 3-atom sweep: {0, x, 1} for x in [c42, 1]
#   (A2) Exact 4-atom / K-atom optimization on {0} U [c42, 1]
#   (A3) What if X is NOT supported on {0} U [c42, 1], ONLY satisfies
#        Gear 2 (Theorem 42 per fiber) on a multi-fiber family?
#        WAIT: In a single-block symmetric family with M fibers, each fiber r
#        is uniform on blocks, wait - in fiber r, EVERY block b can have a
#        DIFFERENT x_{r,b}, and Gear 2 ONLY requires:
#            sum_b w_b (1 - x_{r,b}) h(x_{r,b}) <= (1 - c42) sum_b w_b h(x_{r,b})
#        FOR EACH FIBER r!!
#        WAIT A SECOND!
#        By symmetry across blocks (or in a symmetric matrix x_{r,b} = x_{(r-b) mod M}),
#        the set of marginals WITHIN fiber r is the SAME distribution mu as the
#        set of marginals of a single block ACROSS fibers!!
#        HOLD EVERYTHING!!
#        READ THAT AGAIN!!
#        In a symmetric M x M block-fiber matrix x_{r,b} = mu_val[(r-b) mod M]:
#        - Every coordinate i has the same distribution mu across fibers r!
#        - Every fiber r has the EXACT SAME distribution mu across coordinates i!
#        - Therefore, Gear 2 on fiber r simply says:
#              E_{X ~ mu}[(1 - X) h(X)] <= (1 - c42) E_{X ~ mu}[h(X)]   !!!
#        WAIT A SECOND!! THAT'S HUGE!! LET'S TEST BOTH:
#        (1) Support {0} U [c42, 1] (single-block / i.i.d. per fiber)
#        (2) Symmetric M-fiber M-block: ANY mu on [0, 1] with
#            E[(1 - X) h(X)] <= (1 - c42) E[h(X)]  AND  Gear 1 (indep + mix(th))!
# ==============================================================================

print("=== TEST A1: 3-atom mu = r0*d_0 + rx*d_x + r1*d_1, x >= c42 ===", flush=True)
xs = np.linspace(c42, 0.999, 600)
# For fixed x and r1, r0 = 1 - rx - r1.
# Gear 1 for given th:
#   E_th(mu) = rx^2 h(r_th(x,x)) + 2*r0*rx*h(x) <= rx * h(x)
# Divide by rx > 0:
#   rx * h(r_th(x,x)) + 2*(1 - rx - r1)*h(x) <= h(x)
#   2*r1*h(x) + rx*(2*h(x) - h(r_th(x,x))) >= h(x)
#   r1 >= 0.5 - rx * (1 - 0.5 * h(r_th(x,x))/h(x))
# We want to MINIMIZE p = rx * x + r1 subject to:
#   rx >= 0, r1 >= 0, rx + r1 <= 1, and for all th in thetas:
#   r1 >= 0.5 - rx * (1 - 0.5 * h(r_th(x,x))/h(x))
for name, thetas in [
    ("indep only (th=0)", [0.0]),
    ("th=0 + th*=0.106",  [0.0, 0.10604564]),
    ("all th in [0,1]",   np.linspace(0.0, 1.0, 51)),
]:
    best_p = 1.0
    best_info = None
    # Note: for fixed x, feasible (rx, r1) is a 2D LP!
    # The active constraint is max_th [0.5 - rx*(1 - 0.5*h(r_th)/h(x))],
    # i.e. the th that MAXIMIZES h(r_th(x,x))!
    hx = h(xs)
    max_hr = np.zeros_like(xs)
    for th in thetas:
        max_hr = np.maximum(max_hr, h(r_th(xs, xs, th)))
    slope = 1.0 - 0.5 * max_hr / hx  # constraint: r1 + slope * rx >= 0.5
    # Check vertices of the 2D LP:
    # V1: r1 = 0 => rx = 0.5 / slope (valid if slope > 0 and rx <= 1)
    # V2: rx + r1 = 1 (r0 = 0) => 1 - rx + slope*rx >= 0.5 => (1 - slope)*rx <= 0.5
    #     rx = min(1, 0.5 / (1 - slope)), r1 = 1 - rx
    # V3: rx = 0, r1 = 0.5 => p = 0.5
    for i, x in enumerate(xs):
        sl = slope[i]
        cands = []
        # V1: r1 = 0
        if sl >= 0.5:
            rx = 0.5 / sl
            cands.append((rx * x, 1.0 - rx, rx, 0.0))
        # V2: r0 = 0 (rx + r1 = 1)
        if sl < 1.0:
            rx = min(1.0, 0.5 / (1.0 - sl))
            r1 = 1.0 - rx
            if r1 >= -1e-12 and rx >= 0:
                cands.append((rx * x + r1, 0.0, rx, r1))
        for p, r0, rx, r1 in cands:
            if p < best_p:
                best_p = p
                best_info = (x, r0, rx, r1)
    x, r0, rx, r1 = best_info
    print(f"  {name:20s} | min p = {best_p:.9f} | x={x:.6f}, r0={r0:.6f}, rx={rx:.6f}, r1={r1:.6f}", flush=True)

print("\n=== TEST A2: SYMMETRIC M-FIBER M-BLOCK (ANY mu on [0,1]!) ===", flush=True)
print("  Gear 1: E_{X,Y~mu}[h(r_th(X,Y))] <= E[h(X)]  for th in thetas", flush=True)
print("  Gear 2 (Thm 42 per fiber): E[(1-X)h(X)] <= (1-c42) E[h(X)]", flush=True)
print("  Gear 2b (FULL fiber indep+mix): E_{X,Y~mu}[h(r_th(X,Y))] <= E[h(X)] -- WAIT, that's same as Gear 1 for symmetric matrix!", flush=True)

def solve_sym_mu(K=6, thetas=(0.0, 0.10604564), mode="g2_thm42", restarts=30):
    rng = np.random.default_rng(77)
    best_p = 1.0
    best_sol = None
    for r in range(restarts):
        if r == 0:
            # Evil seed: 3-atom {0.296, 0.45, 1.0} or {0.0, 0.30, 0.50, 1.0}
            xs0 = np.array([0.001, 0.25, 0.31, 0.45, 0.70, 0.999][:K])
            lw0 = np.zeros(K)
        elif r == 1:
            xs0 = np.array([0.001, 0.296, 0.383, 0.50, 0.85, 0.999][:K])
            lw0 = np.array([0.0, 1.5, 0.5, 0.5, -1.0, 0.0][:K])
        else:
            xs0 = rng.uniform(0.01, 0.99, size=K)
            lw0 = rng.normal(0.0, 1.5, size=K)
        z0 = np.concatenate([lw0, np.log(xs0 / (1.0 - xs0))])

        def unpack(z):
            lw = z[:K] - np.max(z[:K])
            w = np.exp(lw); w /= np.sum(w)
            x = 1.0 / (1.0 + np.exp(-np.clip(z[K:], -15, 15)))
            return w, x

        def eval_mu(w, x):
            hx = h(x)
            H = float(np.sum(w * hx))
            p = float(np.sum(w * x))
            viol = 0.0
            if H < 0.02: viol += (0.02 - H)
            # Gear 1
            W = np.outer(w, w)
            X = x[:, None]; Y = x[None, :]
            for th in thetas:
                E_th = float(np.sum(W * h(r_th(X, Y, th))))
                if E_th > H: viol += (E_th - H)
            # Gear 2 (Theorem 42 inside each fiber)
            if mode == "g2_thm42":
                v2 = float(np.sum(w * (1.0 - x) * hx)) - (1.0 - c42) * H
                if v2 > 0: viol += v2
            elif mode == "g2_support":
                # force x in {0} U [c42, 1]
                pass
            return p, viol, H

        def loss(z):
            w, x = unpack(z)
            p, v, _ = eval_mu(w, x)
            return p + 500.0 * v + 20000.0 * v * v

        res = minimize(loss, z0, method='Powell', options={'maxiter': 300, 'ftol': 1e-9})
        w, x = unpack(res.x)
        p, v, H = eval_mu(w, x)
        if v < 1e-7 and p < best_p:
            best_p = p
            best_sol = (w, x, H, v)
    return best_p, best_sol

for name, ths in [
    ("Gear1(th=0) + Gear2(Thm42)",       (0.0,)),
    ("Gear1(th=0,th*) + Gear2(Thm42)",   (0.0, 0.10604564)),
    ("Gear1(all th) + Gear2(Thm42)",     tuple(np.linspace(0.0, 1.0, 21))),
]:
    p_b, sol = solve_sym_mu(K=6, thetas=ths, mode="g2_thm42", restarts=25)
    if sol:
        w, x, H, v = sol
        idx = np.argsort(x)
        w = w[idx]; x = x[idx]
        keep = w > 1e-4
        print(f"  {name:34s} | min p = {p_b:.9f} | H={H:.4f}", flush=True)
        print(f"     x={np.round(x[keep], 5)}  w={np.round(w[keep], 5)}", flush=True)
