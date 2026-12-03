import numpy as np
import torch

torch.set_default_dtype(torch.float64)
c42 = 0.3828852599668
th_star = 0.10604564474

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x <= 1e-11) | (x >= 1.0 - 1e-11), torch.zeros_like(x),
                       -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc)))

def r_th_t(x, y, th):
    return th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# FAST PYTORCH DEEP MARKOV MARTINGALE STRESS-TEST (D = 6, 10, 15, S = 4)
#   Tests BOTH:
#     - per_fiber Theorem 45 at EVERY cut m = 0..D-1 and EVERY state s = 0..S-1
#     - expectation_only Theorem 45 at EVERY cut m = 0..D-1
#     - decoupled J_th = P x P AND diagonal J_th = diag(P)
#     - single theta (0, th*) AND multi-theta (0, th*, 0.5)
# ==============================================================================
def eval_markov_t(D, S, lw, lT, lx, thetas=(0.0, th_star), g2_mode="per_fiber", j_mode="decoupled"):
    w = torch.softmax(lw, dim=0)
    T = torch.softmax(lT, dim=2)  # (D, S, S)
    x = torch.sigmoid(lx)         # (D, S)
    hx = h_t(x)

    P_root = [torch.zeros(S)]
    P_root[0][0] = 1.0
    for d in range(D):
        P_root.append(P_root[-1] @ T[d])
    P_st = torch.stack(P_root[1:], dim=0)  # (D, S)

    p_blocks = torch.sum(P_st * x, dim=1)
    H_blocks = torch.sum(P_st * hx, dim=1)
    H_tot = torch.dot(w, H_blocks)
    pmax = torch.max(p_blocks)

    viol = torch.relu(0.05 - H_tot)

    # Gear 1
    for th in thetas:
        E_th = torch.tensor(0.0)
        for d in range(D):
            pd = P_st[d]
            xd = x[d]
            if th == 0.0 or j_mode == "decoupled":
                Jd = torch.outer(pd, pd)
                E_th = E_th + w[d] * torch.sum(Jd * h_t(r_th_t(xd[:, None], xd[None, :], th)))
            else:
                E_th = E_th + w[d] * torch.dot(pd, h_t(r_th_t(xd, xd, th)))
        viol = viol + torch.relu(E_th - H_tot)

    # Gear 2: TRUE Theorem 45 at EVERY cut m = 0..D-1 (after Z_{m+1}=s, remaining blocks d = m..D-1)
    if g2_mode != "none":
        for m in range(D):
            M_cur = torch.eye(S)
            lhs_vec = torch.zeros(S)
            H_vec = torch.zeros(S)
            for d in range(m, D):
                if d > m:
                    M_cur = M_cur @ T[d]
                p_ds = M_cur @ x[d]
                H_ds = M_cur @ hx[d]
                H_vec = H_vec + w[d] * H_ds
                lhs_vec = lhs_vec + w[d] * (1.0 - p_ds) * H_ds
            diff_s = lhs_vec - (1.0 - c42) * H_vec
            if g2_mode == "per_fiber":
                active = (P_st[m] > 1e-6).double()
                viol = viol + torch.sum(torch.relu(diff_s) * active)
            elif g2_mode == "expectation_only":
                viol = viol + torch.relu(torch.dot(P_st[m], diff_s))
            # ALSO check cut BEFORE T[m] (conditioning on Z_m = s, remaining blocks d = m..D-1)
            # (Already covered for m >= 1 by m-1? Wait: NO! Before T[m] excludes block m-1, while after T[m-1] includes block m-1!)
            if m >= 1:
                M_pre = T[m]
                lhs_pre = torch.zeros(S); H_pre = torch.zeros(S)
                for d in range(m, D):
                    if d > m: M_pre = M_pre @ T[d]
                    p_ds = M_pre @ x[d]; H_ds = M_pre @ hx[d]
                    H_pre = H_pre + w[d] * H_ds
                    lhs_pre = lhs_pre + w[d] * (1.0 - p_ds) * H_ds
                diff_pre = lhs_pre - (1.0 - c42) * H_pre
                if g2_mode == "per_fiber":
                    active_pre = (P_st[m - 1] > 1e-6).double()
                    viol = viol + torch.sum(torch.relu(diff_pre) * active_pre)
                elif g2_mode == "expectation_only":
                    viol = viol + torch.relu(torch.dot(P_st[m - 1], diff_pre))

    return pmax, viol, H_tot, w, p_blocks

def run_mt(D, S, thetas, g2_mode, j_mode, restarts=12, steps=350):
    torch.manual_seed(1919 + D * 7 + S)
    best_p = 1.0; best_info = None
    for r in range(restarts):
        lw = torch.randn(D) * 0.8
        lT = torch.randn(D, S, S) * 1.2
        lx = torch.randn(D, S) * 1.5
        if r == 0:
            # Evil seed: gradual drift to {0.296, 1.0}
            lw[:] = 0.0
            lT[:] = -2.0
            for d in range(D):
                for s in range(S): lT[d, s, s] = 1.5
                lT[d, 0, 1] = -0.3
            lx[:, 0] = -0.86
            lx[:, 1] = 8.0
            if S >= 3: lx[:, 2] = -0.47
            if S >= 4: lx[:, 3] = -8.0
        elif r == 1:
            # Evil seed: staggered increasing weight + low/high split
            lw = torch.linspace(-1.5, 1.5, D)
            lx[:, 0] = -1.0; lx[:, 1] = 7.0
            if S >= 3: lx[:, 2] = 0.2
        lw.requires_grad_(True); lT.requires_grad_(True); lx.requires_grad_(True)
        opt = torch.optim.Adam([lw, lT, lx], lr=0.07)
        for st in range(steps):
            opt.zero_grad()
            pm, v, H, _, _ = eval_markov_t(D, S, lw, lT, lx, thetas, g2_mode, j_mode)
            pen = 40.0 + 600.0 * (st / steps)
            loss = pm + pen * v + 10000.0 * v * v
            loss.backward()
            opt.step()
        with torch.no_grad():
            pm, v, H, w, pb = eval_markov_t(D, S, lw, lT, lx, thetas, g2_mode, j_mode)
            if float(v) < 1e-5 and float(pm) < best_p:
                best_p = float(pm)
                best_info = (float(H), float(v), np.round(w.numpy(), 3), np.round(pb.numpy(), 4))
    return best_p, best_info

print("=== FAST PYTORCH DEEP MARKOV MARTINGALE (D=6, 12, S=4) ===", flush=True)
print(f"Benchmarks: Thm42 = {c42:.7f}, Decoupled2pt = 0.3830515, Quantavane = 0.3831753\n", flush=True)

configs = [
    ("SANITY: D=6,S=3 | G1(decoup) ONLY",                 6, 3, (0.0, th_star),      "none",             "decoupled", 8),
    ("D=6,S=4 | G1(decoup) + Thm45(per_fiber)",           6, 4, (0.0, th_star),      "per_fiber",        "decoupled", 12),
    ("D=6,S=4 | G1(decoup) + Thm45(expectation_only!)",   6, 4, (0.0, th_star),      "expectation_only", "decoupled", 12),
    ("D=6,S=4 | G1(diag!!) + Thm45(per_fiber)",           6, 4, (0.0, th_star),      "per_fiber",        "diag",      12),
    ("D=6,S=4 | G1(diag!!) + Thm45(expectation_only!)",   6, 4, (0.0, th_star),      "expectation_only", "diag",      12),
    ("D=12,S=4| G1(decoup) + Thm45(per_fiber)",          12, 4, (0.0, th_star),      "per_fiber",        "decoupled", 10),
    ("D=12,S=4| G1(diag!!) + Thm45(per_fiber)",          12, 4, (0.0, th_star),      "per_fiber",        "diag",      10),
    ("D=6,S=4 | G1(decoup,0,th*,0.5)+Thm45(per_fib)",     6, 4, (0.0, th_star, 0.5), "per_fiber",        "decoupled", 10),
    ("D=6,S=4 | G1(diag!!,0,th*,0.5)+Thm45(per_fib)",     6, 4, (0.0, th_star, 0.5), "per_fiber",        "diag",      10),
]

for label, D, S, ths, g2m, jm, nr in configs:
    pb, info = run_mt(D, S, ths, g2m, jm, restarts=nr, steps=320)
    if info:
        print(f"  {label:50s} | min pmax = {pb:.7f} | H={info[0]:.4f} | v={info[1]:.1e}", flush=True)
    else:
        print(f"  {label:50s} | NO FEASIBLE", flush=True)
