import numpy as np
from scipy.optimize import linprog, minimize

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
# PART A: Exact 1D Diagonal Dual (K2(x,x) + lam2*(h(r_th(x,x))-h(x)) + alpha*(c42-x)h(x) + eta*h(x) >= 0)
# ==============================================================================
print("=== PART A: Exact 1D Diagonal Dual (J = diag(mu), WITHOUT S_var) ===", flush=True)
xs = np.linspace(1e-5, 1.0 - 1e-5, 2000)
hx = h(xs)
K2d = h(2*xs - xs*xs) - 2*(1 - xs)*hx
D42 = (c42 - xs)*hx
for th in [0.0, 0.10604564474, 0.25, 0.50, 0.90]:
    Mth = h(r_th(xs, xs, th)) - hx
    res = linprog([1.0, 0.0, 0.0],
                  A_ub=np.column_stack([-hx, -Mth, -D42]), b_ub=K2d,
                  bounds=[(None, None), (0, None), (0, None)], method='highs')
    eta, lam2, alpha = res.x
    print(f"  th={th:.5f} | c = {0.5*(1-eta):.8f} | lam2={lam2:.4f} | alpha={alpha:.4f}", flush=True)

# ==============================================================================
# PART B: PATH I NUCLEAR STRESS-TEST (TEST 1C)!!
#   Can a DEEP D-step staggered/continuous martingale (D = 6, 10, 20) slip below
#   0.383175 under ONLY:
#     Gear 1: Root decoupled indep (th=0) AND mix(th*)
#     Gear 2: TRUE Theorem 45 at EVERY cut m = 0, 1, ..., D-1!
#             (Note: we test BOTH (i) per-fiber Theorem 45 AND (ii) expectation-only Theorem 45!)
#
#   Model: D blocks B_1, ..., B_D with weights w_1, ..., w_D (sum = 1).
#   Wait: Consider TWO ultra-adversarial deep-D models!
#
#   MODEL M1 (Exact Absorption / Two-State Markov Chain with D steps!):
#     At each step d = 1..D, a binary event s_d happens (or state transitions in
#     a small Markov chain of S = 3 or 4 states: e.g. state 0 = LOW, state 1 = MID, state 2 = HIGH/1!).
#     WAIT A SECOND!
#     A GENERAL S-STATE MARKOV CHAIN over D steps (d = 0..D):
#       - At step 0: start in state 0 (prob 1).
#       - At each step d = 1..D: transition matrix T_d (S x S) evolves state Z_{d-1} -> Z_d!
#       - Block B_d (weight w_d) has conditional marginal x_d(s) when Z_d = s!
#       - Notice: at cut m (after seeing Z_m = s), the distribution of Z_j (for j > m)
#         given Z_m = s is SIMPLY the row (T_{m+1} ... T_j)[s, :]!!
#       - So we can compute EXACT per-fiber Theorem 45 at EVERY (m, s) for D = 15, S = 4
#         in O(D^2 S^2) = MICROSECONDS!!
#       - AND it subsumes:
#         * continuous small-step random walk martingales!
#         * staggered absorption-at-1 chains!
#         * staggered evil-trick chains (putting 0 on one state and 1 on another)!
#         * arbitrary multi-depth trees with up to S^D paths compressed to S states!
#
#   THIS IS A GENIUS ADVERSARIAL TEST! LET'S RUN IT FOR D = 8 AND D = 15 RIGHT NOW!
# ==============================================================================
print("\n=== PART B: PATH I NUCLEAR STRESS-TEST — DEEP MARKOV MARTINGALE (D=8, 15, S=4) ===", flush=True)
print(f"Benchmarks: Thm42 = {c42:.7f}, Decoupled2pt = 0.3830515, Quantavane = 0.3831753\n", flush=True)

def eval_markov_martingale(D, S, z, thetas=(0.0, th_star), g2_mode="per_fiber", j_mode="decoupled"):
    # Parameters:
    #   - weights w_d for d = 1..D (softmax, D params)
    #   - transition matrix T (S x S, time-homogeneous OR step-dependent!)
    #     Let's use 2 regimes or step-dependent T_d? For D=8, S=3: step-dependent T_d has 8*3*3 = 72 params!
    #     Let's support step-dependent T_d for D=8, S=3 AND time-homogeneous T + step-dependent x_d for D=15, S=4!
    idx = 0
    lw = z[idx:idx+D]; lw = lw - np.max(lw)
    w = np.exp(lw); w /= np.sum(w)
    idx += D

    # Step-dependent transition matrices T[d] of shape (S, S) for d = 0..D-1
    # (from step d to step d+1; at step 0, distribution is e_0)
    T = np.empty((D, S, S))
    for d in range(D):
        lt = z[idx:idx+S*S].reshape(S, S)
        lt = lt - np.max(lt, axis=1, keepdims=True)
        et = np.exp(lt)
        T[d] = et / np.sum(et, axis=1, keepdims=True)
        idx += S * S

    # Marginals x[d, s] in [0, 1] for block d (d=0..D-1) at state s (after transition T[d]!)
    x = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+D*S], -14, 14))).reshape(D, S)

    # Compute P_trans[m][j] = transition matrix from step m (0..D) to step j (m..D), shape (S, S)
    # Note: block d is observed at step d+1 (so after transition T[0]...T[d])!
    # Root state is step 0 (state 0 with prob 1).
    # State distribution at step j (1..D) from root: P_root[j] = (T[0] @ ... @ T[j-1])[0, :]
    P_root = np.zeros((D + 1, S))
    P_root[0, 0] = 1.0
    for d in range(D):
        P_root[d + 1] = P_root[d] @ T[d]

    hx = h(x)  # (D, S)
    # Global marginals and entropy
    p_blocks = np.sum(P_root[1:] * x, axis=1)   # (D,)
    H_blocks = np.sum(P_root[1:] * hx, axis=1)  # (D,)
    H_tot = float(np.dot(w, H_blocks))
    pmax = float(np.max(p_blocks))

    viol = 0.0
    if H_tot < 0.05: viol += (0.05 - H_tot)

    # Gear 1: Root indep (th=0) AND mix(th)
    for th in thetas:
        E_th = 0.0
        for d in range(D):
            if w[d] < 1e-12: continue
            pd = P_root[d + 1]
            xd = x[d]
            if th == 0.0 or j_mode == "decoupled":
                Jd = np.outer(pd, pd)
            elif j_mode == "diag":
                Jd = np.diag(pd)
            E_th += w[d] * float(np.sum(Jd * h(r_th(xd[:, None], xd[None, :], th))))
        if E_th > H_tot: viol += (E_th - H_tot)

    # Gear 2: TRUE Theorem 45 at EVERY cut m = 0, 1, ..., D-1!
    # Cut m is AFTER step m (before block m, i.e. remaining blocks are d = m, m+1, ..., D-1)!
    # Wait: ALSO cut m = 1..D (after block m-1, remaining blocks d = m..D-1)
    # Note: at step m (0 <= m <= D-1), given Z_m = s:
    #   For each remaining block d in m..D-1, Z_{d+1} | (Z_m = s) has distribution M_ms[d] = (T[m]...@T[d])[s, :]!
    #   WAIT: What about AFTER transition T[m] (right when block m is seen, i.e. conditioning on Z_{m+1} = s)?
    #   YES! At cut AFTER selector s_{m+1} (just before block m is sampled!), the remaining blocks are:
    #     - block m with deterministic state s (marginal x[m, s], entropy h(x[m, s]))!
    #     - blocks d > m with state dist (T[m+1] ... T[d])[s, :]!
    #   BOTH cuts (before T[m] AND after T[m]) are valid prefix cuts in the UC family!
    if g2_mode != "none":
        for m in range(D):
            # Cut RIGHT AFTER selector s_{m+1} (conditioning on Z_{m+1} = s, prob P_root[m+1, s]):
            # Remaining blocks are d = m, m+1, ..., D-1!
            M_cur = np.eye(S)  # distribution of Z_{m+1} given Z_{m+1} = s is e_s
            lhs_vec = np.zeros(S)  # sum_{d>=m} w_d (1 - p_d(s)) H_d(s)
            H_vec = np.zeros(S)    # sum_{d>=m} w_d H_d(s)
            for d in range(m, D):
                if d > m:
                    M_cur = M_cur @ T[d]
                # p_d(s) = (M_cur @ x[d])[s], H_d(s) = (M_cur @ hx[d])[s]
                p_ds = M_cur @ x[d]
                H_ds = M_cur @ hx[d]
                H_vec += w[d] * H_ds
                lhs_vec += w[d] * (1.0 - p_ds) * H_ds
            diff_s = lhs_vec - (1.0 - c42) * H_vec  # must be <= 0 for EVERY active state s!
            if g2_mode == "per_fiber":
                active = (P_root[m + 1] > 1e-7)
                v = float(np.sum(np.maximum(0.0, diff_s[active])))
                viol += v
            elif g2_mode == "expectation_only":
                v = float(np.dot(P_root[m + 1], diff_s))
                if v > 0: viol += v

    return pmax, viol, H_tot, w, p_blocks, x, P_root

def run_markov(D, S, thetas=(0.0, th_star), g2_mode="per_fiber", j_mode="decoupled", restarts=12, maxiter=180):
    n_par = D + D * S * S + D * S
    rng = np.random.default_rng(1999 + D * 13 + S)
    best_p = 1.0; best_sol = None
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.2, size=n_par)
        if r == 0:
            # Evil seed: slow random walk / drift toward 0.296 and 1.0
            z0[:D] = 0.0
            # Mostly stay in state 0, slowly leak into state 1 (x=1.0) and state 2 (x=0.0 or 0.5)
            idx = D
            for d in range(D):
                lt = np.full((S, S), -2.5)
                np.fill_diagonal(lt, 1.5)
                lt[0, 1] = -0.5
                z0[idx:idx+S*S] = lt.ravel()
                idx += S * S
            xs_init = np.zeros((D, S))
            xs_init[:, 0] = -0.85  # ~0.30
            xs_init[:, 1] = 6.0    # ~0.998
            if S >= 3: xs_init[:, 2] = -0.47  # ~0.383
            if S >= 4: xs_init[:, 3] = 0.5    # ~0.62
            z0[idx:] = xs_init.ravel()
        elif r == 1:
            # Evil seed 2: early blocks low/1, late blocks near c42 + 0.5
            z0[:D] = np.linspace(-1.0, 1.0, D)
        def loss(z):
            p, v, *_ = eval_markov_martingale(D, S, z, thetas, g2_mode, j_mode)
            return p + 400.0 * v + 40000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': maxiter, 'ftol': 1e-8})
        p, v, H, w, pb, x, Pr = eval_markov_martingale(D, S, res.x, thetas, g2_mode, j_mode)
        if v < 1e-6 and p < best_p:
            best_p = p
            best_sol = (H, w, pb, x, Pr, v)
    return best_p, best_sol

for label, D, S, g2m, jm in [
    ("SANITY: D=6,S=3 | G1 ONLY (decoupled)",           6, 3, "none",             "decoupled"),
    ("D=6,S=3 | G1(decoup) + Thm45(per_fiber)",         6, 3, "per_fiber",        "decoupled"),
    ("D=6,S=3 | G1(decoup) + Thm45(expectation_only!)", 6, 3, "expectation_only", "decoupled"),
    ("D=6,S=3 | G1(diag!!) + Thm45(per_fiber)",         6, 3, "per_fiber",        "diag"),
    ("D=6,S=3 | G1(diag!!) + Thm45(expectation_only!)", 6, 3, "expectation_only", "diag"),
    ("D=10,S=3| G1(decoup) + Thm45(per_fiber)",        10, 3, "per_fiber",        "decoupled"),
    ("D=10,S=3| G1(diag!!) + Thm45(per_fiber)",        10, 3, "per_fiber",        "diag"),
]:
    pb, sol = run_markov(D, S, (0.0, th_star), g2m, jm, restarts=8, maxiter=150)
    if sol:
        H, w, p_bl, x, Pr, v = sol
        print(f"  {label:49s} | min pmax = {pb:.7f} | H={H:.4f} | top_w={np.round(np.sort(w)[-3:], 3)}", flush=True)
    else:
        print(f"  {label:49s} | NO FEASIBLE", flush=True)
