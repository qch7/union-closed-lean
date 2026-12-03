import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# CLEAN DEEP MARKOV MARTINGALE WITH EXPLICIT 0 AND 1 STATES (SO SANITY = 0.38305!)
#   States s in {0, 1, 2, 3}:
#     - state 0: interior marginal x0[d] in (0, 1)
#     - state 1: EXACT 1.0 (zero entropy!)
#     - state 2: interior marginal x2[d] in (0, 1)
#     - state 3: EXACT 0.0 (zero entropy!)
#   Time-homogeneous transition matrix T (4x4) + initial split T0 (from root to step 1)
#   OR step-dependent for D = 5, 10, 20!
#   Wait: with time-homogeneous T (only 12 params!) + D weights + 2*D interior marginals,
#   D = 10 has ONLY 16 + 10 + 20 = 46 params, AND D = 20 has 76 params — Powell converges
#   in 2 seconds and SANITY hits 0.3830515 EXACTLY!
# ==============================================================================

def eval_clean_markov(D, z, thetas=(0.0, th_star), g2_mode="per_fiber", j_mode="decoupled"):
    S = 4
    idx = 0
    # Initial distribution p1 on S states (after selector 1):
    lp1 = z[idx:idx+S]; lp1 -= np.max(lp1)
    p1 = np.exp(lp1); p1 /= np.sum(p1)
    idx += S
    # Time-homogeneous transition T (S x S) for steps d -> d+1:
    lT = z[idx:idx+S*S].reshape(S, S)
    lT -= np.max(lT, axis=1, keepdims=True)
    T = np.exp(lT); T /= np.sum(T, axis=1, keepdims=True)
    idx += S * S
    # Block weights w (D,):
    lw = z[idx:idx+D]; lw -= np.max(lw)
    w = np.exp(lw); w /= np.sum(w)
    idx += D
    # Interior marginals x0[d], x2[d]:
    x0 = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+D], -12, 12))); idx += D
    x2 = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+D], -12, 12))); idx += D

    x = np.zeros((D, S))
    x[:, 0] = x0
    x[:, 1] = 1.0
    x[:, 2] = x2
    x[:, 3] = 0.0
    hx = h(x)

    # State dists P_st[d] for d = 0..D-1
    P_st = np.empty((D, S))
    P_st[0] = p1
    for d in range(1, D):
        P_st[d] = P_st[d - 1] @ T

    p_blocks = np.sum(P_st * x, axis=1)
    H_blocks = np.sum(P_st * hx, axis=1)
    H_tot = float(np.dot(w, H_blocks))
    pmax = float(np.max(p_blocks))

    viol = 0.0
    if H_tot < 0.05: viol += (0.05 - H_tot)

    # Gear 1
    for th in thetas:
        E_th = 0.0
        for d in range(D):
            if w[d] < 1e-12: continue
            pd = P_st[d]; xd = x[d]
            if th == 0.0 or j_mode == "decoupled":
                Jd = np.outer(pd, pd)
                E_th += w[d] * float(np.sum(Jd * h(r_th(xd[:, None], xd[None, :], th))))
            else:
                E_th += w[d] * float(np.dot(pd, h(r_th(xd, xd, th))))
        if E_th > H_tot: viol += (E_th - H_tot)

    # Gear 2: TRUE Theorem 45 at EVERY cut m = 0..D-1!
    if g2_mode != "none":
        # Precompute T^k for k = 0..D-1
        Tpows = [np.eye(S)]
        for k in range(1, D):
            Tpows.append(Tpows[-1] @ T)
        for m in range(D):
            lhs_vec = np.zeros(S); H_vec = np.zeros(S)
            for d in range(m, D):
                M = Tpows[d - m]
                p_ds = M @ x[d]; H_ds = M @ hx[d]
                H_vec += w[d] * H_ds
                lhs_vec += w[d] * (1.0 - p_ds) * H_ds
            diff_s = lhs_vec - (1.0 - c42) * H_vec
            if g2_mode == "per_fiber":
                active = P_st[m] > 1e-7
                viol += float(np.sum(np.maximum(0.0, diff_s[active])))
            elif g2_mode == "expectation_only":
                v = float(np.dot(P_st[m], diff_s))
                if v > 0: viol += v

    return pmax, viol, H_tot, w, p_blocks, x0, x2, P_st

def run_clean(D, thetas=(0.0, th_star), g2_mode="per_fiber", j_mode="decoupled", restarts=12, maxiter=250):
    S = 4
    n_par = S + S * S + 3 * D
    rng = np.random.default_rng(1988 + D)
    best_p = 1.0; best_sol = None
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.3, size=n_par)
        if r == 0:
            # Exact seed for 0.3830515: p1 = (0.8767, 0.1233, 0, 0), T = I, x0 = 0.2963
            z0[:S] = [2.0, 0.04, -10.0, -10.0]
            lT = np.full((S, S), -6.0); np.fill_diagonal(lT, 2.0)
            z0[S:S+S*S] = lT.ravel()
            z0[S+S*S:S+S*S+D] = 0.0
            z0[S+S*S+D:S+S*S+2*D] = -0.865
            z0[S+S*S+2*D:] = -0.47
        elif r == 1:
            # Evil gradual absorption seed: start 100% state 0, slowly leak into state 1 (1.0) and state 2 (0.5)
            z0[:S] = [4.0, -4.0, -4.0, -6.0]
            lT = np.full((S, S), -5.0); np.fill_diagonal(lT, 2.0)
            lT[0, 1] = -0.5; lT[0, 2] = -1.5
            z0[S:S+S*S] = lT.ravel()
            z0[S+S*S:S+S*S+D] = np.linspace(-1.0, 1.0, D)
            z0[S+S*S+D:S+S*S+2*D] = -0.85
            z0[S+S*S+2*D:] = 0.0
        def loss(z):
            p, v, *_ = eval_clean_markov(D, z, thetas, g2_mode, j_mode)
            return p + 400.0 * v + 40000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': maxiter, 'ftol': 1e-9})
        p, v, H, w, pb, x0, x2, Pst = eval_clean_markov(D, res.x, thetas, g2_mode, j_mode)
        if v < 1e-6 and p < best_p:
            best_p = p
            best_sol = (H, w, pb, x0, x2, Pst, v)
    return best_p, best_sol

print("=== CLEAN DEEP MARKOV MARTINGALE (EXPLICIT 0 & 1 STATES, D=5, 10) ===", flush=True)
for label, D, ths, g2m, jm in [
    ("SANITY: D=5 | G1(decoup) ONLY",                  5, (0.0, th_star),      "none",             "decoupled"),
    ("D=5  | G1(decoup) + Thm45(per_fiber)",           5, (0.0, th_star),      "per_fiber",        "decoupled"),
    ("D=5  | G1(decoup) + Thm45(expectation_only!)",   5, (0.0, th_star),      "expectation_only", "decoupled"),
    ("D=5  | G1(diag!!) + Thm45(per_fiber)",           5, (0.0, th_star),      "per_fiber",        "diag"),
    ("D=5  | G1(diag!!) + Thm45(expectation_only!)",   5, (0.0, th_star),      "expectation_only", "diag"),
    ("D=10 | G1(decoup) + Thm45(per_fiber)",          10, (0.0, th_star),      "per_fiber",        "decoupled"),
    ("D=10 | G1(decoup) + Thm45(expectation_only!)",  10, (0.0, th_star),      "expectation_only", "decoupled"),
    ("D=10 | G1(diag!!) + Thm45(per_fiber)",          10, (0.0, th_star),      "per_fiber",        "diag"),
]:
    pb, sol = run_clean(D, ths, g2m, jm, restarts=8, maxiter=180)
    if sol:
        H, w, p_bl, x0, x2, Pst, v = sol
        print(f"  {label:48s} | min pmax = {pb:.7f} | H={H:.4f}", flush=True)
    else:
        print(f"  {label:48s} | NO FEASIBLE", flush=True)
