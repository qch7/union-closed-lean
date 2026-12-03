import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# MOMENT OF TRUTH: MULTI-DEPTH TREE WITH DECOUPLED J_theta = P_d x P_d!
#   (Achievable by Interleaved-Hash selectors for any theta < 1, AND is the
#    exact worst case allowed by Theorem 44: J_theta >= mu x mu!)
#
#   Sanity check: D=1, G1(0, th*) ONLY MUST hit 0.38305149!
#   Then turn on Gear 2 (Fiber-Conditioned Theorem 42 at EVERY node (d, a))
#   and test D = 1, 2, 3, 4 with STAGGERED BLOCKS at all depths!
# ==============================================================================

def eval_decoupled_tree(D, M, z, g1_thetas=(0.0, th_star), g2_mode="thm42", g3_on=False):
    idx = 0
    q = []
    for d in range(1, D + 1):
        cnt = 1 << (d - 1)
        qd = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+cnt], -10, 10)))
        q.append(qd)
        idx += cnt
    n_w = (D + 1) * M
    lw = z[idx:idx+n_w]
    lw = lw - np.max(lw)
    w = np.exp(lw)
    w = (w / np.sum(w)).reshape(D + 1, M)
    idx += n_w
    x = []
    for d in range(D + 1):
        cnt = 1 << d
        xd = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+M*cnt], -14, 14))).reshape(M, cnt)
        x.append(xd)
        idx += M * cnt

    P = [np.array([1.0])]
    for d in range(1, D + 1):
        prev = P[d - 1]
        qd = q[d - 1]
        cur = np.empty(1 << d)
        cur[0::2] = prev * (1.0 - qd)
        cur[1::2] = prev * qd
        P.append(cur)

    H_tot = 0.0
    pmax = 0.0
    for d in range(D + 1):
        for b in range(M):
            if w[d, b] < 1e-12: continue
            H_tot += w[d, b] * float(np.dot(P[d], h(x[d][b])))
            pb = float(np.dot(P[d], x[d][b]))
            if pb > pmax: pmax = pb

    viol = 0.0
    if H_tot < 0.05: viol += (0.05 - H_tot)

    # Gear 1: Decoupled J_theta = P_d x P_d (worst case of Theorem 44!)
    for th in g1_thetas:
        E_th = 0.0
        for d in range(D + 1):
            Jd = np.outer(P[d], P[d])
            for b in range(M):
                if w[d, b] < 1e-12: continue
                xd = x[d][b]
                E_th += w[d, b] * float(np.sum(Jd * h(r_th(xd[:, None], xd[None, :], th))))
        if E_th > H_tot: viol += (E_th - H_tot)

    # Gear 2: Fiber-Conditioned Theorem 42 at EVERY node (d0, a0)!
    if g2_mode != "none":
        for d0 in range(D + 1):
            for a0 in range(1 << d0):
                if P[d0][a0] < 1e-9: continue
                P_sub = [np.array([1.0])]
                for d in range(d0 + 1, D + 1):
                    sz = P_sub[-1].shape[0]
                    base = a0 << (d - 1 - d0)
                    qd = q[d - 1][base:base + sz]
                    nxt = np.empty(2 * sz)
                    nxt[0::2] = P_sub[-1] * (1.0 - qd)
                    nxt[1::2] = P_sub[-1] * qd
                    P_sub.append(nxt)

                H_sub = 0.0
                lhs_42 = 0.0
                for d in range(d0, D + 1):
                    ps = P_sub[d - d0]
                    sz = ps.shape[0]
                    base = a0 << (d - d0)
                    for b in range(M):
                        if w[d, b] < 1e-12: continue
                        xb = x[d][b][base:base + sz]
                        p_ba = float(np.dot(ps, xb))
                        H_ba = float(np.dot(ps, h(xb)))
                        H_sub += w[d, b] * H_ba
                        lhs_42 += w[d, b] * (1.0 - p_ba) * H_ba

                if g2_mode == "thm42":
                    v = lhs_42 - (1.0 - c42) * H_sub
                    if v > 0: viol += v
                elif g2_mode == "full":
                    for th in g1_thetas:
                        E_sub = 0.0
                        for d in range(d0, D + 1):
                            ps = P_sub[d - d0]
                            Jd = np.outer(ps, ps)
                            sz = ps.shape[0]
                            base = a0 << (d - d0)
                            for b in range(M):
                                if w[d, b] < 1e-12: continue
                                xb = x[d][b][base:base + sz]
                                E_sub += w[d, b] * float(np.sum(Jd * h(r_th(xb[:, None], xb[None, :], th))))
                        if E_sub > H_sub: viol += (E_sub - H_sub)

    # Gear 3: Cross-fiber F_{(a0,0)} U F_{(a0,1)} <= F_{(a0,1)}
    if g3_on:
        for d0 in range(D):
            for a0 in range(1 << d0):
                if P[d0][a0] < 1e-9: continue
                def cond_probs(d_start, a_start):
                    ps = [np.array([1.0])]
                    for d in range(d_start + 1, D + 1):
                        sz = ps[-1].shape[0]
                        base = a_start << (d - 1 - d_start)
                        qd = q[d - 1][base:base + sz]
                        nxt = np.empty(2 * sz)
                        nxt[0::2] = ps[-1] * (1.0 - qd)
                        nxt[1::2] = ps[-1] * qd
                        ps.append(nxt)
                    return ps
                P0 = cond_probs(d0 + 1, 2 * a0)
                P1 = cond_probs(d0 + 1, 2 * a0 + 1)
                H1 = 0.0; E01 = 0.0
                for d in range(d0 + 1, D + 1):
                    p0 = P0[d - (d0 + 1)]; p1 = P1[d - (d0 + 1)]
                    sz = p0.shape[0]
                    b0 = (2 * a0) << (d - (d0 + 1))
                    b1 = (2 * a0 + 1) << (d - (d0 + 1))
                    W01 = np.outer(p0, p1)
                    for b in range(M):
                        if w[d, b] < 1e-12: continue
                        x0 = x[d][b][b0:b0 + sz]; x1 = x[d][b][b1:b1 + sz]
                        H1 += w[d, b] * float(np.dot(p1, h(x1)))
                        E01 += w[d, b] * float(np.sum(W01 * h(x0[:, None] + x1[None, :] - x0[:, None]*x1[None, :])))
                if E01 > H1: viol += (E01 - H1)

    return pmax, viol, H_tot, w, q, x

def run_dec(D, M, g1_thetas, g2_mode, g3_on, restarts=16, maxiter=220):
    n_params = (1 << D) - 1 + (D + 1) * M + M * ((1 << (D + 1)) - 1)
    rng = np.random.default_rng(100 + D * 37 + M * 7)
    best_p = 1.0
    best_sol = None
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.3, size=n_params)
        if r == 0:
            # Evil seed: C_{K,q} at d=1..D, q=0.123, x=(0.296, 0.999)
            z0[:] = 0.0
            z0[:(1 << D) - 1] = -1.96
            idx = (1 << D) - 1
            z0[idx:idx + M] = -8.0
            idx += (D + 1) * M
            for d in range(D + 1):
                cnt = 1 << d
                for b in range(M):
                    for a in range(cnt):
                        if d == 0: z0[idx] = -0.47
                        elif a % 2 == 0: z0[idx] = -0.86
                        else: z0[idx] = 8.0
                        idx += 1
        elif r == 1 and D >= 2:
            # Evil staggered seed: d=1..D-1 have (0.296, 1.0), d=D has (0.383, 0.383) with HUGE weight!
            z0[:] = 0.0
            z0[:(1 << D) - 1] = -1.96
            idx = (1 << D) - 1
            z0[idx:idx + M] = -8.0
            z0[idx + M:idx + D*M] = 0.0
            z0[idx + D*M:idx + (D+1)*M] = 2.0
            idx += (D + 1) * M
            for d in range(D + 1):
                cnt = 1 << d
                for b in range(M):
                    for a in range(cnt):
                        if d == D: z0[idx] = -0.47
                        elif a % 2 == 0: z0[idx] = -0.86
                        else: z0[idx] = 8.0
                        idx += 1
        def loss(z):
            p, v, _, _, _, _ = eval_decoupled_tree(D, M, z, g1_thetas, g2_mode, g3_on)
            return p + 400.0 * v + 30000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': maxiter, 'ftol': 1e-9})
        p, v, H, w, q, x = eval_decoupled_tree(D, M, res.x, g1_thetas, g2_mode, g3_on)
        if v < 1e-6 and p < best_p:
            best_p = p
            best_sol = (H, w, q, x, v)
    return best_p, best_sol

print("=== MOMENT OF TRUTH: DECOUPLED (J_th = P x P) MULTI-DEPTH TREE ===", flush=True)
print(f"Benchmarks: Thm42 = {c42:.9f}, Decoupled2pt = 0.383051490, Quantavane = 0.383175260\n", flush=True)

configs = [
    ("D=1,M=1 | G1(0,th*) ONLY (SANITY!)",        1, 1, (0.0, th_star), "none",  False, 10),
    ("D=1,M=2 | G1(0,th*) + G2(thm42)",           1, 2, (0.0, th_star), "thm42", False, 15),
    ("D=2,M=1 | G1(0,th*) + G2(thm42)",           2, 1, (0.0, th_star), "thm42", False, 18),
    ("D=2,M=2 | G1(0,th*) + G2(thm42)",           2, 2, (0.0, th_star), "thm42", False, 18),
    ("D=3,M=1 | G1(0,th*) + G2(thm42)",           3, 1, (0.0, th_star), "thm42", False, 18),
    ("D=2,M=1 | G1(0,th*) + G2(full)",            2, 1, (0.0, th_star), "full",  False, 15),
    ("D=3,M=1 | G1(0,th*) + G2(full)",            3, 1, (0.0, th_star), "full",  False, 15),
    ("D=3,M=1 | G1(0,th*) + G2(thm42) + G3",      3, 1, (0.0, th_star), "thm42", True,  15),
]

for label, D, M, ths, g2, g3, nr in configs:
    p_b, sol = run_dec(D, M, ths, g2, g3, restarts=nr, maxiter=220)
    if sol:
        H, w, q, x, v = sol
        print(f"  {label:40s} | min pmax = {p_b:.7f} | H={H:.4f} | w_d={np.round(w.sum(axis=1), 3)}", flush=True)
    else:
        print(f"  {label:40s} | NO FEASIBLE", flush=True)
