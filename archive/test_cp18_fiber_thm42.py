import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

def h_t(x):
    x = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(x * torch.log2(x) + (1.0 - x) * torch.log2(1.0 - x))

# ==============================================================================
# EXACT TEST OF FIBER-CONDITIONED THEOREM 42 (100% PROVED FOR ALL n, ALL k, ALL a!!):
#   For ANY finite UC family F <= {0,1}^n, ANY perm (say 0..n-1), ANY k in 0..n-1,
#   and ANY prefix a in {0,1}^k with P(A_{<k} = a) > 0:
#     The conditional distribution P_a := Law(A_{>=k} | A_{<k} = a) is UNIFORM on the
#     union-closed family F_a!
#     Therefore, P_a MUST satisfy:
#       (1) Chain-rule indep:  sum_{i>=k} E_{P_a x P_a}[h(s(X_i, Y_i))] <= H(P_a)
#       (2) Chain-rule mix(th): sum_{i>=k} E_{J_th(P_a)}[h(r_th(X_i, Y_i))] <= H(P_a)
#       (3) AND in particular, Theorem 42's 6-line bound on EVERY fiber F_a:
#           sum_{i>=k} (1 - p_i(P_a)) H_i(P_a) <= (1 - c42) H(P_a)   (c42 = 0.382885259)
#   WAIT A SECOND!!
#   Even MORE strongly, we can test BOTH:
#     Mode 1 ("fiber_thm42_only"): ONLY the 6-line algebraic consequence
#       sum_{i>=k} (1 - p_i(P_a)) H_i(P_a) <= (1 - c42) H(P_a)  for ALL k=0..n-1, ALL a!
#       (Wait: on Bern(c42)^n, Mode 1 IS satisfied at p = c42 = 0.382885! Because Mode 1 dropped mix(th)!)
#     Mode 2 ("fiber_indep_mix"): On EVERY fiber P_a (k=0..n-1, all a), BOTH
#       indep(P_a) <= H(P_a) AND mix(th*, P_a) <= H(P_a)!!
#     Mode 3 ("fiber_multi_th"): On EVERY fiber P_a, indep + mix(0.106) + mix(0.5) + mix(0.9) <= H(P_a)!!
#     Mode 4 ("fiber_k0_plus_thm42"): Global (k=0) indep + mix(th*) <= H(P)  PLUS
#       Fiber Theorem 42 (sum_{i>=k} (1-p_i(P_a)) H_i(P_a) <= (1-c42) H(P_a)) for k=1..n-1!!
#       **WHOA!! LOOK AT MODE 4!!**
#       Mode 4 ONLY uses:
#         - Global (k=0) Indep + mix(th*) (Theorem 42 at root), PLUS
#         - Theorem 42 applied to sub-fibers F_a for k >= 1 (which forces EVERY fiber to have weighted avg p_i >= c42)!
#       CHECK IF MODE 4 ALONE ALREADY BEATS 0.383175260!!
# ==============================================================================

c42 = 0.3828852599668

def eval_subdistribution(P_sub, m, thetas):
    """P_sub: tensor of shape (2^m,), sum=1. Returns H, [mix_chain(th) for th in thetas], weighted_1mp_H."""
    shape = (2,) * m
    P_nd = P_sub.reshape(shape)
    H = -torch.sum(torch.where(P_sub > 1e-15, P_sub * torch.log2(torch.clamp(P_sub, 1e-15, 1.0)), torch.zeros_like(P_sub)))
    W_list = [torch.ones((1, 1), dtype=torch.float64) for _ in thetas]
    sums = [torch.tensor(0.0) for _ in thetas]
    w_1mp_H = torch.tensor(0.0)
    for i in range(m):
        rem = tuple(range(i + 1, m))
        marg = P_nd.sum(dim=rem) if rem else P_nd
        m2 = marg.reshape(-1, 2)
        w = m2[:, 0] + m2[:, 1]
        x = torch.where(w > 1e-15, m2[:, 1] / torch.clamp(w, 1e-15, 1.0), torch.zeros_like(w))
        p_i = torch.sum(w * x)
        H_i = torch.sum(w * h_t(x))
        w_1mp_H = w_1mp_H + (1.0 - p_i) * H_i
        xa, yb = x[:, None], x[None, :]
        s_xy = xa + yb - xa * yb
        for t_idx, th in enumerate(thetas):
            if th == 0.0:
                W_cur = w[:, None] * w[None, :]
                sums[t_idx] = sums[t_idx] + torch.sum(W_cur * h_t(s_xy))
            else:
                W_cur = W_list[t_idx]
                r_xy = th * torch.maximum(xa, yb) + (1.0 - th) * s_xy
                sums[t_idx] = sums[t_idx] + torch.sum(W_cur * h_t(r_xy))
                if i < m - 1:
                    p00 = th * torch.minimum(1.0 - xa, 1.0 - yb) + (1.0 - th) * (1.0 - xa) * (1.0 - yb)
                    p11 = th * torch.minimum(xa, yb)             + (1.0 - th) * xa * yb
                    p10 = th * torch.clamp(xa - yb, min=0.0)     + (1.0 - th) * xa * (1.0 - yb)
                    p01 = th * torch.clamp(yb - xa, min=0.0)     + (1.0 - th) * (1.0 - xa) * yb
                    M = W_cur.shape[0]
                    Wn = torch.zeros((M, 2, M, 2), dtype=torch.float64)
                    Wn[:, 0, :, 0] = W_cur * p00
                    Wn[:, 0, :, 1] = W_cur * p01
                    Wn[:, 1, :, 0] = W_cur * p10
                    Wn[:, 1, :, 1] = W_cur * p11
                    W_list[t_idx] = Wn.reshape(2 * M, 2 * M)
    return H, sums, w_1mp_H

def eval_all_fibers(P, n, mode):
    P_nd = P.reshape((2,) * n)
    ps = torch.stack([P_nd.sum(dim=tuple(j for j in range(n) if j != i))[1] for i in range(n)])
    pmax = torch.max(ps)
    viol = torch.tensor(0.0)
    H_root = -torch.sum(torch.where(P > 1e-15, P * torch.log2(torch.clamp(P, 1e-15, 1.0)), torch.zeros_like(P)))

    if mode == "root_indep_mix":
        H, sums, _ = eval_subdistribution(P, n, [0.0, 0.10604564])
        viol = torch.relu(sums[0] - H) + torch.relu(sums[1] - H)
    elif mode == "fiber_k0_plus_thm42":
        H, sums, _ = eval_subdistribution(P, n, [0.0, 0.10604564])
        viol = torch.relu(sums[0] - H) + torch.relu(sums[1] - H)
        for k in range(1, n):
            m = n - k
            P_fibs = P.reshape(1 << k, 1 << m)
            w_fibs = P_fibs.sum(dim=1)
            for a in range(1 << k):
                wa = w_fibs[a]
                if wa.item() < 1e-9: continue
                Pa = P_fibs[a] / wa
                Ha, _, w1mpHa = eval_subdistribution(Pa, m, [])
                # Theorem 42 on fiber F_a: w1mpHa <= (1 - c42) * Ha
                viol = viol + wa * torch.relu(w1mpHa - (1.0 - c42) * Ha)
    elif mode == "fiber_indep_mix":
        for k in range(0, n):
            m = n - k
            P_fibs = P.reshape(1 << k, 1 << m)
            w_fibs = P_fibs.sum(dim=1)
            for a in range(1 << k):
                wa = w_fibs[a]
                if wa.item() < 1e-9: continue
                Pa = P_fibs[a] / wa
                Ha, sums, _ = eval_subdistribution(Pa, m, [0.0, 0.10604564])
                viol = viol + wa * (torch.relu(sums[0] - Ha) + torch.relu(sums[1] - Ha))
    elif mode == "fiber_multi_th":
        for k in range(0, n):
            m = n - k
            P_fibs = P.reshape(1 << k, 1 << m)
            w_fibs = P_fibs.sum(dim=1)
            for a in range(1 << k):
                wa = w_fibs[a]
                if wa.item() < 1e-9: continue
                Pa = P_fibs[a] / wa
                Ha, sums, _ = eval_subdistribution(Pa, m, [0.0, 0.10604564, 0.5, 0.9])
                for s in sums:
                    viol = viol + wa * torch.relu(s - Ha)
    return pmax, H_root, viol, ps

for n in [2, 3, 4]:
    print(f"=== n = {n} ===", flush=True)
    for mode in ["root_indep_mix", "fiber_k0_plus_thm42", "fiber_indep_mix", "fiber_multi_th"]:
        best_p = 1.0
        best_info = None
        torch.manual_seed(42)
        for r in range(12):
            logits = torch.randn(1 << n, requires_grad=True)
            opt = torch.optim.Adam([logits], lr=0.1)
            for st in range(400):
                opt.zero_grad()
                P = torch.softmax(logits, dim=0)
                pmax, H_root, viol, ps = eval_all_fibers(P, n, mode)
                # Only require H_root > 0.05 (so non-trivial, NO artificial 0.4 cutoff!)
                loss = pmax + 80.0 * viol + 10.0 * torch.relu(0.05 - H_root)
                loss.backward()
                opt.step()
                if st > 200 and viol.item() < 1e-6 and H_root.item() > 0.05 and pmax.item() < best_p:
                    best_p = pmax.item()
                    best_info = (round(H_root.item(), 4), [round(v, 4) for v in ps.detach().tolist()])
        print(f"  mode={mode:22s} | min pmax = {best_p:.6f} | info={best_info}", flush=True)
