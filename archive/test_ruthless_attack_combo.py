import math, time
import numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def F_zclamp_t(x, y, gamma):
    z_lo = torch.maximum(x, y)
    z_ind = x + y - x * y
    z_star = torch.minimum(z_ind, torch.maximum(torch.full_like(x, 0.5), z_lo))
    return (1.0 - gamma) * z_lo + gamma * z_star

def eval_tree(mu_leaf, q_leaf, D, gamma):
    R, L = mu_leaf.shape
    q1 = q_leaf[:, :, None].expand(R, L, L)
    q2 = q_leaf[:, None, :].expand(R, L, L)
    P_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :]
    H_ind = torch.sum(P_ind * h_bin_t(q1 + q2 - q1 * q2), dim=(1, 2))

    P_joint = torch.ones((R, 1, 1), dtype=torch.float64)
    p_bits = []
    for k in range(D):
        K = 1 << k
        mu_k1 = mu_leaf.view(R, 2 * K, L // (2 * K)).sum(dim=2).view(R, K, 2)
        mu_k = mu_k1.sum(dim=2)
        p_bits.append(mu_k1[:, :, 1].sum(dim=1))
        denom = torch.where(mu_k > 1e-15, mu_k, torch.ones_like(mu_k))
        q = mu_k1[:, :, 1] / denom
        x = q[:, :, None].expand(R, K, K)
        y = q[:, None, :].expand(R, K, K)
        z = F_zclamp_t(x, y, gamma)
        p00 = torch.clamp(1.0 - z, min=0.0)
        p01 = torch.clamp(z - x, min=0.0)
        p10 = torch.clamp(z - y, min=0.0)
        p11 = torch.clamp(x + y - z, min=0.0)
        P_next = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
        P_next[:, :, 0, :, 0] = P_joint * p00
        P_next[:, :, 0, :, 1] = P_joint * p01
        P_next[:, :, 1, :, 0] = P_joint * p10
        P_next[:, :, 1, :, 1] = P_joint * p11
        P_joint = P_next.reshape(R, 2 * K, 2 * K)

    z_tail = F_zclamp_t(q1, q2, gamma)
    H_fg = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_ind, H_fg, H_A, max_p

# ==============================================================================
# PART 1: Deeper trees D=4, 5, 6 and scan (w0, gamma)
# ==============================================================================
print("=== PART 1: Depth D=4, 5, 6 trees for combo(w0, gamma) and max(indep, F_gamma) ===", flush=True)
configs = [
    ("max_g0.70",   0.70, None),
    ("combo_0.30_g0.70", 0.70, 0.30),
    ("combo_0.20_g0.70", 0.70, 0.20),
    ("combo_0.15_g0.70", 0.70, 0.15),
    ("combo_0.20_g0.65", 0.65, 0.20),
    ("combo_0.20_g0.75", 0.75, 0.20),
]

for name, gamma, w0 in configs:
    print(f"\n--- {name} ---", flush=True)
    for D in [4, 5, 6]:
        L = 1 << D
        R = 100 if D <= 5 else 40
        steps = 1200 if D <= 5 else 800
        torch.manual_seed(10100 + D + int(gamma*100) + (0 if w0 is None else int(w0*1000)))
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_fg, H_A, max_p = eval_tree(mu_l, q_l, D, gamma)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.05)
            g_fg  = (H_fg - H_A) / torch.clamp(H_A, min=0.05)
            obj = torch.maximum(g_ind, g_fg) if w0 is None else (w0 * g_ind + (1.0 - w0) * g_fg)
            w_pen = 50.0 if step < steps//3 else (500.0 if step < 2*steps//3 else 5000.0)
            loss = torch.sum(max_p + w_pen * torch.relu(obj + 1e-4)**2 + 50.0 * torch.relu(0.05 - H_A)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_fg, H_A, max_p = eval_tree(mu_l, q_l, D, gamma)
            g_ind = (H_ind - H_A) / H_A
            g_fg  = (H_fg - H_A) / H_A
            obj = torch.maximum(g_ind, g_fg) if w0 is None else (w0 * g_ind + (1.0 - w0) * g_fg)
            valid = (obj <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  D={D}: NO counterexample! min obj={obj.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_fg={g_fg[idx].item():+.5f})", flush=True)
                if D == 5:
                    ml = mu_l[idx].numpy()
                    ql = q_l[idx].numpy()
                    top = sorted([(ml[u], bin(u)[2:].zfill(D), ql[u]) for u in range(L) if ml[u] > 1e-2], reverse=True)
                    print(f"       top leaves (w, path, q): {[(round(a,4), b, round(c,4)) for a,b,c in top[:8]]}", flush=True)

# ==============================================================================
# PART 2: Exact 2-stage attack: Macro-bit separates delta_0 from continuous-prefix Moffat!
# AND 3-component continuous SDE (delta_0, Bern(q), delta_1)!
# ==============================================================================
print("\n=== PART 2: Exact 2-stage (delta_0 + continuous-prefix Moffat) attack! ===", flush=True)
# mu = w * (1^D x delta_0^M) + (1-w) * (0^D x Moffat_cont_prefix(q, lam))
# Actually, generalize bit 1:
#   branch 1 (prob r1): mix of delta_0, Bern(q), delta_1
#   branch 0 (prob 1-r1): continuous-prefix Moffat(q, lam)
# Let's first test pure w*(1 x delta_0) + (1-w)*(0 x Moffat_cont(q, lam)) over ALL (w, q, lam)!
def estimate_a00_grid(rho, lams, n_mc=40000, n_steps=350, dt=0.05):
    rng = np.random.default_rng(12345)
    out = []
    sq_dt = math.sqrt(dt)
    sq_1mrho2 = math.sqrt(max(0.0, 1.0 - rho*rho))
    for lam in lams:
        logit_lam = math.log(lam / (1.0 - lam))
        LA = np.zeros(n_mc)
        LB = np.zeros(n_mc)
        for _ in range(n_steps):
            pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
            pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
            z1 = rng.standard_normal(n_mc)
            z2 = rng.standard_normal(n_mc)
            LA += (pA - 0.5) * dt + sq_dt * z1
            LB += (pB - 0.5) * dt + sq_dt * (rho * z1 + sq_1mrho2 * z2)
        pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
        pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
        out.append(float(np.mean((1.0 - pA) * (1.0 - pB))))
    return np.array(out)

gamma = 0.70
rho = 1.0 - gamma
lams = np.linspace(0.05, 0.50, 46)
a00_vals = estimate_a00_grid(rho, lams)

for w0_comb in [0.0, 0.15, 0.20, 0.30]:
    best_p = 1.0
    best_cfg = None
    for w in np.linspace(0.0, 0.42, 85):
        z_w = (1.0 - gamma) * w + gamma * min(2*w - w*w, 0.5)
        p00_w = 1.0 - z_w
        p01_w = z_w - w
        for q in np.linspace(0.15, 0.65, 101):
            hq = h_bin(q)
            if hq < 1e-6: continue
            hz_ind = h_bin(2*q - q*q)
            z_qq = (1.0 - gamma) * q + gamma * min(2*q - q*q, max(0.5, q))
            hz_fg = h_bin(z_qq)
            for idx_l, lam in enumerate(lams):
                p_tail = (1.0 - w) * (lam + (1.0 - lam) * q)
                p_max = max(w, p_tail)
                if p_max >= best_p:
                    continue
                H_A = (1.0 - w) * (1.0 - lam) * hq
                # indep
                H_ind = (1.0 - w)**2 * (1.0 - lam)**2 * hz_ind + 2 * w * (1.0 - w) * (1.0 - lam) * hq
                # F_gamma
                a00 = a00_vals[idx_l]
                H_fg = p00_w * a00 * hz_fg + 2 * p01_w * (1.0 - lam) * hq
                val = w0_comb * (H_ind - H_A) + (1.0 - w0_comb) * (H_fg - H_A)
                if val <= 0.0:
                    best_p = p_max
                    best_cfg = (w, q, lam, (H_ind - H_A)/H_A, (H_fg - H_A)/H_A)
    print(f"  2-stage (delta_0 + cont-Moffat) w0={w0_comb:.2f}: min max_p = {best_p:.6f}, cfg={best_cfg}", flush=True)
