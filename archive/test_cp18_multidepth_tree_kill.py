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
# EXACT ASYMPTOTIC DEPTH-D TREE MODEL WITH REAL CAUSAL COUPLING J_theta!
#
# Structure:
#   A depth-D binary tree of selector bits s_1, s_2, ..., s_D (negligible entropy
#   compared to huge blocks of size L -> infty).
#   At each depth d = 0, 1, ..., D, after observing prefix a in {0,1}^d, there is
#   a block B_d of relative size w_d (sum_{d=0}^D w_d = 1) whose bits are i.i.d.
#   Bern(x_d(a)) given prefix a (or even M_d sub-blocks per depth!).
#
#   Wait: EVEN MORE GENERAL!
#   At each depth d in {1, ..., D}:
#     - Selector bit s_d has conditional prob q_d(a) = P[s_d = 1 | s_{<d} = a]
#       for each a in {0,1}^{d-1}.
#     - Between s_d and s_{d+1}, there are M sub-blocks (b = 0..M-1) with sizes
#       w_{d, b} >= 0, and marginal x_{d, b}(a) in [0, 1] for each a in {0,1}^d!
#     - Also at depth 0 (before s_1), there can be blocks with x_{0, b}.
#
#   EXACT CAUSAL COUPLING J_theta on the selector tree:
#     For a given theta in [0, 1]:
#     At depth 0: J_0 has prob 1 on (empty, empty).
#     Going from depth d-1 to depth d:
#       Given (a, b) with joint prob J_{d-1}[a, b]:
#       Let p = q_d(a), r = q_d(b).
#       Under mix(theta) coupling of s_d(A) ~ Bern(p) and s_d(B) ~ Bern(r):
#         P(0, 0) = theta * (1 - max(p, r)) + (1 - theta) * (1 - p) * (1 - r)
#         P(1, 1) = theta * min(p, r)       + (1 - theta) * p * r
#         P(0, 1) = theta * max(0, r - p)   + (1 - theta) * (1 - p) * r
#         P(1, 0) = theta * max(0, p - r)   + (1 - theta) * p * (1 - r)
#       (Check: marginals are Bern(p) and Bern(r), and P(s_d(A) U s_d(B) = 1) = r_th(p, r, theta)!)
#     Then for every block (d, b) at depth d:
#       Its contribution to E[H(A_i U B_{theta,i} | A_{<i}, B_{theta,<i})] is EXACTLY:
#         w_{d,b} * sum_{a, a' in {0,1}^d} J_d[a, a'] * h(r_th(x_{d,b}(a), x_{d,b}(a'), theta))!
#     WAIT A SECOND! What about the chain-rule coupling INSIDE block (d, b)?
#     Inside block (d, b), the L bits are i.i.d. given prefix a, so once (a, a') is
#     fixed, each bit in block (d, b) sees (x_{d,b}(a), x_{d,b}(a')) — NO further
#     prefix dependence, so J_d[a, a'] is 100% EXACT!
#
#   EXACT FIBER-CONDITIONED THEOREM 42 (Gear 2) AT EVERY NODE (d, a):
#     At prefix a in {0,1}^d (for EVERY d = 0..D and EVERY a in {0,1}^d):
#     The remaining blocks are all (d', b) with d' >= d!
#     For a remaining block (d', b) with d' >= d:
#       - Its marginal inside fiber F_a is:
#           p_{d',b}(a) = E[ x_{d',b}(S_{\le d'}) | S_{\le d} = a ]
#       - Its chain-rule entropy inside fiber F_a is:
#           H_{d',b}(a) = E[ h(x_{d',b}(S_{\le d'})) | S_{\le d} = a ]
#       - Wait: what about the EXACT Theorem 42 on fiber F_a?!
#           sum_{d' >= d, b} w_{d',b} * (1 - p_{d',b}(a)) * H_{d',b}(a)
#             <= (1 - c42) * sum_{d' >= d, b} w_{d',b} * H_{d',b}(a)   !!
#       - AND what if we ALSO test FULL fiber causal-mix on F_a?
#           (i.e. running causal coupling STARTING AT NODE a for the subtree below a!)
#
#   THIS IS 100% EXACT — ZERO APPROXIMATION, ZERO DECOUPLED ASSUMPTION!
# ==============================================================================

def build_and_eval(D, M, z, g1_thetas=(0.0, th_star), g2_mode="thm42", g3_on=False):
    # Parameters:
    # 1) q_d(a) for d=1..D, a in 0..2^(d-1)-1: total 2^D - 1 params
    # 2) weights w_{d,b} for d=0..D, b=0..M-1: total (D+1)*M params (softmax)
    # 3) marginals x_{d,b}(a) for d=0..D, b=0..M-1, a in 0..2^d-1: total M*(2^(D+1)-1) params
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
        xd = 1.0 / (1.0 + np.exp(-np.clip(z[idx:idx+M*cnt], -12, 12))).reshape(M, cnt)
        x.append(xd)
        idx += M * cnt

    # Compute node probabilities P_d[a] for d=0..D
    P = [np.array([1.0])]
    for d in range(1, D + 1):
        prev = P[d - 1]
        qd = q[d - 1]
        cur = np.empty(1 << d)
        cur[0::2] = prev * (1.0 - qd)
        cur[1::2] = prev * qd
        P.append(cur)

    # Global entropy H and per-block global marginals p_{d,b}
    H_tot = 0.0
    pmax = 0.0
    for d in range(D + 1):
        for b in range(M):
            if w[d, b] < 1e-12:
                continue
            H_tot += w[d, b] * float(np.dot(P[d], h(x[d][b])))
            pb = float(np.dot(P[d], x[d][b]))
            if pb > pmax:
                pmax = pb

    viol = 0.0
    if H_tot < 0.05:
        viol += (0.05 - H_tot)

    # Helper: compute J_theta tables starting from subtree rooted at (d0, a0)
    def causal_J_from(d0, a0, th):
        # Returns list J_rel for depth d = d0..D, where J_rel[d - d0] is (2^(d-d0), 2^(d-d0))
        J_list = [np.array([[1.0]])]
        for d in range(d0 + 1, D + 1):
            Jprev = J_list[-1]
            sz = Jprev.shape[0]
            # Global prefix indices under (d0, a0) at depth d-1
            base = a0 << (d - 1 - d0)
            p_vec = q[d - 1][base:base + sz]
            p = p_vec[:, None]
            r = p_vec[None, :]
            p00 = th * (1.0 - np.maximum(p, r)) + (1.0 - th) * (1.0 - p) * (1.0 - r)
            p11 = th * np.minimum(p, r)         + (1.0 - th) * p * r
            p01 = th * np.maximum(0.0, r - p)   + (1.0 - th) * (1.0 - p) * r
            p10 = th * np.maximum(0.0, p - r)   + (1.0 - th) * p * (1.0 - r)
            Jcur = np.empty((2 * sz, 2 * sz))
            Jcur[0::2, 0::2] = Jprev * p00
            Jcur[1::2, 1::2] = Jprev * p11
            Jcur[0::2, 1::2] = Jprev * p01
            Jcur[1::2, 0::2] = Jprev * p10
            J_list.append(Jcur)
        return J_list

    # Gear 1: Root causal coupling for each th in g1_thetas
    for th in g1_thetas:
        J_list = causal_J_from(0, 0, th)
        E_th = 0.0
        for d in range(D + 1):
            Jd = J_list[d]
            for b in range(M):
                if w[d, b] < 1e-12:
                    continue
                xd = x[d][b]
                E_th += w[d, b] * float(np.sum(Jd * h(r_th(xd[:, None], xd[None, :], th))))
        if E_th > H_tot:
            viol += (E_th - H_tot)

    # Gear 2: Fiber-Conditioned Theorem 42 (or full causal) at EVERY node (d0, a0)
    if g2_mode != "none":
        for d0 in range(D + 1):
            for a0 in range(1 << d0):
                if P[d0][a0] < 1e-9:
                    continue
                # Compute conditional probs P_sub[d - d0] for d = d0..D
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
                        if w[d, b] < 1e-12:
                            continue
                        xb = x[d][b][base:base + sz]
                        p_ba = float(np.dot(ps, xb))
                        H_ba = float(np.dot(ps, h(xb)))
                        H_sub += w[d, b] * H_ba
                        lhs_42 += w[d, b] * (1.0 - p_ba) * H_ba

                if g2_mode == "thm42":
                    v = lhs_42 - (1.0 - c42) * H_sub
                    if v > 0:
                        viol += v
                elif g2_mode == "full":
                    for th in g1_thetas:
                        J_sub = causal_J_from(d0, a0, th)
                        E_sub = 0.0
                        for d in range(d0, D + 1):
                            Jd = J_sub[d - d0]
                            sz = Jd.shape[0]
                            base = a0 << (d - d0)
                            for b in range(M):
                                if w[d, b] < 1e-12:
                                    continue
                                xb = x[d][b][base:base + sz]
                                E_sub += w[d, b] * float(np.sum(Jd * h(r_th(xb[:, None], xb[None, :], th))))
                        if E_sub > H_sub:
                            viol += (E_sub - H_sub)

    # Gear 3: Cross-fiber F_{(a0,0)} U F_{(a0,1)} <= F_{(a0,1)} (indep chain-rule lower bound)
    if g3_on:
        for d0 in range(D):
            for a0 in range(1 << d0):
                if P[d0][a0] < 1e-9:
                    continue
                # Conditional distributions under (d0+1, 2*a0) and (d0+1, 2*a0+1)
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
                H1 = 0.0
                E01 = 0.0
                for d in range(d0 + 1, D + 1):
                    p0 = P0[d - (d0 + 1)]
                    p1 = P1[d - (d0 + 1)]
                    sz = p0.shape[0]
                    b0 = (2 * a0) << (d - (d0 + 1))
                    b1 = (2 * a0 + 1) << (d - (d0 + 1))
                    W01 = np.outer(p0, p1)
                    for b in range(M):
                        if w[d, b] < 1e-12:
                            continue
                        x0 = x[d][b][b0:b0 + sz]
                        x1 = x[d][b][b1:b1 + sz]
                        H1 += w[d, b] * float(np.dot(p1, h(x1)))
                        E01 += w[d, b] * float(np.sum(W01 * h(x0[:, None] + x1[None, :] - x0[:, None]*x1[None, :])))
                if E01 > H1:
                    viol += (E01 - H1)

    return pmax, viol, H_tot, w, q, x

def run_attack(D, M, g1_thetas, g2_mode, g3_on, restarts=16, maxiter=250):
    n_params = (1 << D) - 1 + (D + 1) * M + M * ((1 << (D + 1)) - 1)
    rng = np.random.default_rng(42 + D * 100 + M * 10)
    best_p = 1.0
    best_sol = None
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.2, size=n_params)
        # Seed 0: staggered adversary! Put all weight at depths 1..D, low q, x=(0.30, 0.99)
        if r == 0:
            z0[:] = 0.0
            # q ~ 0.12
            z0[:(1 << D) - 1] = -2.0
            # w: tiny at d=0, equal at d=1..D
            idx = (1 << D) - 1
            z0[idx:idx + M] = -8.0
            idx += (D + 1) * M
            for d in range(D + 1):
                cnt = 1 << d
                for b in range(M):
                    for a in range(cnt):
                        if d == 0:
                            z0[idx] = -0.47  # ~0.383
                        elif a % 2 == 0:
                            z0[idx] = -0.85  # ~0.30
                        else:
                            z0[idx] = 4.0    # ~0.98
                        idx += 1
        elif r == 1:
            # Seed 1: concentrate weight at d=D (last layer), mixed x near 0.383 and 1
            z0[:] = 0.0
            z0[:(1 << D) - 1] = -2.5
            idx = (1 << D) - 1
            z0[idx:idx + D*M] = -5.0
            z0[idx + D*M:idx + (D+1)*M] = 0.0
        def loss(z):
            p, v, _, _, _, _ = build_and_eval(D, M, z, g1_thetas, g2_mode, g3_on)
            return p + 300.0 * v + 20000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': maxiter, 'ftol': 1e-8})
        p, v, H, w, q, x = build_and_eval(D, M, res.x, g1_thetas, g2_mode, g3_on)
        if v < 1e-6 and p < best_p:
            best_p = p
            best_sol = (H, w, q, x, v)
    return best_p, best_sol

print("=== MULTI-DEPTH EXACT CAUSAL-COUPLING TREE ATTACK ===", flush=True)
print(f"Benchmarks: Thm42 = {c42:.9f}, Moffat = 0.383099298, Quantavane = 0.383175260\n", flush=True)

configs = [
    ("D=1,M=2 | G1(0,th*) ONLY (sanity)",         1, 2, (0.0, th_star), "none",  False, 10),
    ("D=1,M=2 | G1(0,th*) + G2(thm42)",           1, 2, (0.0, th_star), "thm42", False, 15),
    ("D=2,M=2 | G1(0,th*) ONLY (sanity)",         2, 2, (0.0, th_star), "none",  False, 10),
    ("D=2,M=2 | G1(0,th*) + G2(thm42)",           2, 2, (0.0, th_star), "thm42", False, 18),
    ("D=2,M=2 | G1(0,th*) + G2(full)",            2, 2, (0.0, th_star), "full",  False, 15),
    ("D=2,M=2 | G1(0,th*) + G2(thm42) + G3",      2, 2, (0.0, th_star), "thm42", True,  15),
    ("D=3,M=1 | G1(0,th*) + G2(thm42)",           3, 1, (0.0, th_star), "thm42", False, 18),
    ("D=3,M=1 | G1(0,th*) + G2(thm42) + G3",      3, 1, (0.0, th_star), "thm42", True,  15),
]

for label, D, M, ths, g2, g3, nr in configs:
    p_b, sol = run_attack(D, M, ths, g2, g3, restarts=nr, maxiter=220)
    if sol:
        H, w, q, x, v = sol
        print(f"  {label:40s} | min pmax = {p_b:.7f} | H={H:.4f} | w_by_d={np.round(w.sum(axis=1), 3)}", flush=True)
    else:
        print(f"  {label:40s} | NO FEASIBLE", flush=True)
