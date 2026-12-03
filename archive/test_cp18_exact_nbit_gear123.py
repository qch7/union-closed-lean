import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

c42 = 0.3828852599668
th_star = 0.10604564474

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def r_th_t(x, y, th):
    return th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# Exact n-bit probability distribution P on {0, 1}^n (2^n states)!
# Wait: for general n-bit P, we compute:
#   - Exact prefix probabilities P_k[a] for k=0..n, a in 0..2^k-1
#   - Exact conditional marginals X_k[a] = P(A_k=1 | A_{<k}=a) for k=0..n-1
#   - Exact causal-coupling joint distribution J_{th, k}[a, b] on {0,1}^k x {0,1}^k
#   - Exact decoupled joint distribution J_{0, k}[a, b] = P_k[a] * P_k[b]
#   - Exact Gear 1 (using TRUE causal J_th AND/OR decoupled P_k x P_k!)
#   - Exact Gear 2 (Fiber-Conditioned Theorem 42 at EVERY prefix (k, a) for k=0..n-1!)
#   - Exact Gear 3 (Per-node cross-fiber F_{(a,0)} U F_{(a,1)} <= F_{(a,1)}!)

def eval_nbit(logits, n, g1_thetas=(0.0, th_star), g1_mode="causal", g2_on=True, g3_on=False):
    P_full = torch.softmax(logits, dim=0)  # shape (2^n,)
    # Reshape to (2, 2, ..., 2)
    # Prefix a of length k corresponds to first k bits (MSB to LSB)
    P_pref = [None] * (n + 1)
    P_pref[n] = P_full
    for k in range(n - 1, -1, -1):
        P_pref[k] = P_pref[k + 1].view(1 << k, 2).sum(dim=1)

    # X[k][a] = P(A_k = 1 | A_{<k} = a), shape (2^k,)
    X = []
    for k in range(n):
        p_pair = P_pref[k + 1].view(1 << k, 2)
        denom = P_pref[k] + 1e-15
        X.append(p_pair[:, 1] / denom)

    # Global marginals p_i for i = 0..n-1
    ps = []
    P_nd = P_full.view([2] * n)
    for i in range(n):
        dims = [d for d in range(n) if d != i]
        pi = P_nd.sum(dim=dims)[1]
        ps.append(pi)
    ps_t = torch.stack(ps)
    pmax = torch.max(ps_t)

    # Global entropy H = sum_k sum_a P_k[a] h(X[k][a])
    H_tot = torch.tensor(0.0)
    for k in range(n):
        H_tot = H_tot + torch.sum(P_pref[k] * h_t(X[k]))

    viol = torch.relu(0.15 - H_tot)

    # Gear 1: Root indep + mix(th)
    for th in g1_thetas:
        if g1_mode == "causal":
            J = torch.ones((1, 1))
            E_th = torch.tensor(0.0)
            for k in range(n):
                xk = X[k]
                E_th = E_th + torch.sum(J * h_t(r_th_t(xk[:, None], xk[None, :], th)))
                if k < n - 1:
                    p = xk[:, None]
                    r = xk[None, :]
                    p00 = th * (1.0 - torch.maximum(p, r)) + (1.0 - th) * (1.0 - p) * (1.0 - r)
                    p11 = th * torch.minimum(p, r)         + (1.0 - th) * p * r
                    p01 = th * torch.relu(r - p)           + (1.0 - th) * (1.0 - p) * r
                    p10 = th * torch.relu(p - r)           + (1.0 - th) * p * (1.0 - r)
                    sz = 1 << k
                    Jnew = torch.empty((2 * sz, 2 * sz))
                    Jnew[0::2, 0::2] = J * p00
                    Jnew[1::2, 1::2] = J * p11
                    Jnew[0::2, 1::2] = J * p01
                    Jnew[1::2, 0::2] = J * p10
                    J = Jnew
        else:
            # Decoupled P_k x P_k
            E_th = torch.tensor(0.0)
            for k in range(n):
                xk = X[k]
                pk = P_pref[k]
                J = torch.outer(pk, pk)
                E_th = E_th + torch.sum(J * h_t(r_th_t(xk[:, None], xk[None, :], th)))
        viol = viol + torch.relu(E_th - H_tot)

    # Gear 2: Fiber-Conditioned Theorem 42 at EVERY prefix (k, a), k = 0..n-1
    if g2_on:
        for k in range(n):
            # For each prefix a in 0..2^k-1, slice P_nd along first k dims
            # Reshape P_full to (2^k, 2^(n-k))
            m = n - k
            P_fibs = P_full.view(1 << k, 1 << m)
            p_a = P_pref[k]  # (2^k,)
            # Normalized fiber distributions: Q[a, s] = P(A_{>=k} = s | A_{<k} = a)
            Q = P_fibs / (p_a[:, None] + 1e-15)  # (2^k, 2^m)
            # Compute for each remaining bit j = 0..m-1:
            #   p_j(a) = P(A_{k+j} = 1 | A_{<k} = a)
            #   H_j(a) = H(A_{k+j} | A_{k..k+j-1}, A_{<k} = a) = E[h(X[k+j]) | A_{<k} = a]
            H_sub = torch.zeros(1 << k)
            lhs_42 = torch.zeros(1 << k)
            Q_nd = Q.view([1 << k] + [2] * m)
            for j in range(m):
                # p_j(a)
                sum_dims = [1 + d for d in range(m) if d != j]
                if sum_dims:
                    pj_a = Q_nd.sum(dim=sum_dims)[:, 1]
                else:
                    pj_a = Q_nd[:, 1]
                # H_j(a): P_pref[k+j] reshaped to (2^k, 2^j), normalized by p_a
                Q_pref_j = P_pref[k + j].view(1 << k, 1 << j) / (p_a[:, None] + 1e-15)
                X_kj = X[k + j].view(1 << k, 1 << j)
                Hj_a = torch.sum(Q_pref_j * h_t(X_kj), dim=1)
                H_sub = H_sub + Hj_a
                lhs_42 = lhs_42 + (1.0 - pj_a) * Hj_a
            # Weighted by mask p_a > 1e-7 (actually weight by p_a or unweighted!)
            # Note: exact Gear 2 holds for EVERY a with p_a > 0! Weighting by (p_a > 1e-6) enforces all active fibers.
            active = (p_a > 1e-6).double()
            v_k = torch.relu(lhs_42 - (1.0 - c42) * H_sub) * active
            viol = viol + torch.sum(v_k)

    # Gear 3: Per-node cross-fiber F_{(a,0)} U F_{(a,1)} <= F_{(a,1)} (indep chain-rule lower bound)
    if g3_on:
        for k in range(n - 1):
            m = n - (k + 1)
            # Pairs (a, 0) and (a, 1) at prefix length k+1
            P_pair = P_full.view(1 << k, 2, 1 << m)
            p_a0 = P_pref[k + 1].view(1 << k, 2)[:, 0]
            p_a1 = P_pref[k + 1].view(1 << k, 2)[:, 1]
            active = ((p_a0 > 1e-6) & (p_a1 > 1e-6)).double()
            # For each j = 0..m-1: compare E_{Q0 x Q1}[h(X0 + X1 - X0*X1)] with H_j(a, 1)
            H1_sub = torch.zeros(1 << k)
            E01_sub = torch.zeros(1 << k)
            for j in range(m):
                P_kj = P_pref[k + 1 + j].view(1 << k, 2, 1 << j)
                Q0_j = P_kj[:, 0, :] / (p_a0[:, None] + 1e-15)
                Q1_j = P_kj[:, 1, :] / (p_a1[:, None] + 1e-15)
                X_kj = X[k + 1 + j].view(1 << k, 2, 1 << j)
                X0_j = X_kj[:, 0, :]
                X1_j = X_kj[:, 1, :]
                H1_sub = H1_sub + torch.sum(Q1_j * h_t(X1_j), dim=1)
                # E_{Q0 x Q1}[h(X0 + X1 - X0*X1)]
                W01 = Q0_j[:, :, None] * Q1_j[:, None, :]
                S01 = X0_j[:, :, None] + X1_j[:, None, :] - X0_j[:, :, None] * X1_j[:, None, :]
                E01_sub = E01_sub + torch.sum(W01 * h_t(S01), dim=(1, 2))
            viol = viol + torch.sum(torch.relu(E01_sub - H1_sub) * active)

    return pmax, viol, H_tot, ps_t

def opt_nbit(n, g1_thetas, g1_mode, g2_on, g3_on, restarts=15, steps=350):
    torch.manual_seed(42 + n)
    best_p = 1.0
    best_info = None
    for r in range(restarts):
        logits = torch.randn(1 << n, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.08)
        for st in range(steps):
            opt.zero_grad()
            pmax, viol, H_tot, _ = eval_nbit(logits, n, g1_thetas, g1_mode, g2_on, g3_on)
            pen = 20.0 + 300.0 * (st / steps)
            loss = pmax + pen * viol + 2000.0 * viol * viol
            loss.backward()
            opt.step()
        with torch.no_grad():
            pmax, viol, H_tot, ps_t = eval_nbit(logits, n, g1_thetas, g1_mode, g2_on, g3_on)
            pv, vv, hv = float(pmax), float(viol), float(H_tot)
            if vv < 1e-5 and pv < best_p:
                best_p = pv
                best_info = (hv, vv, [round(float(x), 4) for x in ps_t])
    return best_p, best_info

print("=== EXACT GENERAL n-BIT DISTRIBUTION P on {0,1}^n (ZERO ASSUMPTIONS!) ===", flush=True)
for n in [3, 4]:
    print(f"\n--- n = {n} (2^{n} = {1<<n} states) ---", flush=True)
    for label, g1m, g2, g3 in [
        ("G1(causal) ONLY",              "causal",    False, False),
        ("G1(decoupled) ONLY",           "decoupled", False, False),
        ("G1(causal) + G2(Fiber Thm42)", "causal",    True,  False),
        ("G1(decoup) + G2(Fiber Thm42)", "decoupled", True,  False),
        ("G1(causal) + G2 + G3",         "causal",    True,  True),
    ]:
        pb, info = opt_nbit(n, (0.0, th_star), g1m, g2, g3, restarts=14, steps=300)
        if info:
            print(f"  {label:32s} | min pmax = {pb:.7f} | H={info[0]:.4f} | ps={info[2]}", flush=True)
        else:
            print(f"  {label:32s} | NO FEASIBLE", flush=True)
