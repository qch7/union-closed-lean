import math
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

def F_zclamp_s(x, y, gamma):
    z_lo = max(x, y)
    z_ind = x + y - x * y
    z_star = min(z_ind, max(0.5, z_lo))
    return (1.0 - gamma) * z_lo + gamma * z_star

def estimate_a00_grid(rho, lams, n_mc=40000, n_steps=350, dt=0.05):
    if rho <= 1e-12:
        return (1.0 - lams) ** 2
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

print("=== PART 1: EXACT 2-stage (delta_0 + cont-Moffat) AND pure cont-Moffat scan over (gamma, w0) ===", flush=True)
lams = np.linspace(0.05, 0.50, 46)
ws   = np.linspace(0.0, 0.42, 85)
qs   = np.linspace(0.18, 0.55, 75)

for gamma in [0.70, 0.80, 0.90, 0.95, 1.00]:
    rho = 1.0 - gamma
    a00_vals = estimate_a00_grid(rho, lams)
    print(f"\n--- gamma = {gamma:.2f} (rho = {rho:.2f}) ---", flush=True)
    for w0 in [0.30, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95]:
        # 1. Pure Bern(p)
        p_bern = 0.5
        for p in np.linspace(0.38, 0.49, 1101):
            val = w0 * (h_bin(2*p - p*p) - h_bin(p)) + (1.0 - w0) * (h_bin(F_zclamp_s(p, p, gamma)) - h_bin(p))
            if val <= 0:
                p_bern = p
                break
        # 2. Pure cont-Moffat (w = 0)
        best_moffat = 1.0
        for q in qs:
            hq = h_bin(q)
            hz_ind = h_bin(2*q - q*q)
            hz_fg  = h_bin(F_zclamp_s(q, q, gamma))
            for idx_l, lam in enumerate(lams):
                p_tail = lam + (1.0 - lam) * q
                if p_tail >= best_moffat: continue
                H_A = (1.0 - lam) * hq
                H_ind = (1.0 - lam)**2 * hz_ind
                H_fg  = a00_vals[idx_l] * hz_fg
                if w0 * (H_ind - H_A) + (1.0 - w0) * (H_fg - H_A) <= 0.0:
                    best_moffat = p_tail
        # 3. 2-stage (delta_0 + cont-Moffat)
        best_2st = 1.0
        best_cfg = None
        for w in ws:
            z_w = F_zclamp_s(w, w, gamma)
            p00_w = 1.0 - z_w
            p01_w = z_w - w
            for q in qs:
                hq = h_bin(q)
                hz_ind = h_bin(2*q - q*q)
                hz_fg  = h_bin(F_zclamp_s(q, q, gamma))
                for idx_l, lam in enumerate(lams):
                    p_tail = (1.0 - w) * (lam + (1.0 - lam) * q)
                    p_max = max(w, p_tail)
                    if p_max >= best_2st: continue
                    H_A = (1.0 - w) * (1.0 - lam) * hq
                    H_ind = (1.0 - w)**2 * (1.0 - lam)**2 * hz_ind + 2 * w * (1.0 - w) * (1.0 - lam) * hq
                    H_fg  = p00_w * a00_vals[idx_l] * hz_fg + 2 * p01_w * (1.0 - lam) * hq
                    if w0 * (H_ind - H_A) + (1.0 - w0) * (H_fg - H_A) <= 0.0:
                        best_2st = p_max
                        best_cfg = (round(w,3), round(q,3), round(lam,3))
        print(f"  w0={w0:.2f}: Bern={p_bern:.5f}  cont-Moffat={best_moffat:.5f}  2-stage={best_2st:.5f} {best_cfg}", flush=True)
