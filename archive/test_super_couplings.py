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

def H_rho_s(x, y, rho0):
    z_lo = max(x, y)
    z_ind = x + y - x * y
    z_mix = (1.0 - rho0) * z_ind + rho0 * z_lo
    return min(z_mix, max(0.5, z_lo))

def H_rho_t(x, y, rho0):
    z_lo = torch.maximum(x, y)
    z_ind = x + y - x * y
    z_mix = (1.0 - rho0) * z_ind + rho0 * z_lo
    return torch.minimum(z_mix, torch.maximum(torch.full_like(x, 0.5), z_lo))

def F_neg_s(x, y, beta=1.0):
    # beta=0: indep; beta=1: min(x+y, max(0.5, max(x,y)))
    z_lo = max(x, y)
    z_ind = x + y - x * y
    z_hi = min(x + y, 1.0)
    z_mix = (1.0 - beta) * z_ind + beta * z_hi
    return min(z_mix, max(0.5, z_lo))

def F_neg_t(x, y, beta=1.0):
    z_lo = torch.maximum(x, y)
    z_ind = x + y - x * y
    z_hi = torch.minimum(x + y, torch.ones_like(x))
    z_mix = (1.0 - beta) * z_ind + beta * z_hi
    return torch.minimum(z_mix, torch.maximum(torch.full_like(x, 0.5), z_lo))

def estimate_a00_fine(rho, lams, n_mc=60000, n_steps=400, dt=0.05):
    if abs(rho) <= 1e-12:
        return (1.0 - lams) ** 2
    rng = np.random.default_rng(777)
    out = []
    sq_dt = math.sqrt(dt)
    sq_1mrho2 = math.sqrt(max(0.0, 1.0 - rho * rho))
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

# ==============================================================================
# PART 1: EXACT fine-grid check of H_{rho0} alone and w0*indep + (1-w0)*H_{rho0}!
# ==============================================================================
print("=== PART 1: Fine-grid cont-Moffat & 2-stage for H_{rho0}(x,y) = min((1-rho0)*z_ind + rho0*max, max(0.5,max)) ===", flush=True)
lams_c = np.linspace(0.04, 0.44, 41)
qs_f = np.linspace(0.18, 0.50, 321)
lams_f = np.linspace(0.04, 0.44, 401)
ws_f = np.linspace(0.0, 0.40, 81)

for rho0 in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    a00_c = estimate_a00_fine(rho0, lams_c, n_mc=50000, n_steps=400, dt=0.05)
    a00_f = np.interp(lams_f, lams_c, a00_c)

    # First check H_{rho0} ALONE on cont-Moffat:
    best_alone = 1.0
    best_al_cfg = None
    for q in qs_f:
        hq = h_bin(q)
        hz = h_bin(H_rho_s(q, q, rho0))
        # Need a00_f * hz <= (1 - lams_f) * hq
        mask = (a00_f * hz) <= (1.0 - lams_f) * hq
        if np.any(mask):
            p_vals = lams_f[mask] + (1.0 - lams_f[mask]) * q
            idx = np.argmin(p_vals)
            if p_vals[idx] < best_alone:
                best_alone = float(p_vals[idx])
                best_al_cfg = (round(float(q), 4), round(float(lams_f[mask][idx]), 4))
    print(f"\n--- H_rho0 (rho0={rho0:.2f}): ALONE cont-Moffat = {best_alone:.6f} at (q,lam)={best_al_cfg} ---", flush=True)

    # Now check w0*indep + (1-w0)*H_{rho0} on Bern, cont-Moffat, 2-stage!
    for w0 in [0.30, 0.40, 0.50, 0.60, 0.70]:
        # Bern
        p_bern = 0.5
        for p in np.linspace(0.38, 0.49, 1101):
            if w0 * (h_bin(2*p - p*p) - h_bin(p)) + (1.0 - w0) * (h_bin(H_rho_s(p, p, rho0)) - h_bin(p)) <= 0:
                p_bern = p
                break
        # cont-Moffat (exact fine grid!)
        best_m = 1.0
        best_m_cfg = None
        for q in qs_f:
            hq = h_bin(q)
            hz_i = h_bin(2*q - q*q)
            hz_h = h_bin(H_rho_s(q, q, rho0))
            H_A = (1.0 - lams_f) * hq
            H_i = (1.0 - lams_f)**2 * hz_i
            H_h = a00_f * hz_h
            val = w0 * (H_i - H_A) + (1.0 - w0) * (H_h - H_A)
            mask = val <= 0.0
            if np.any(mask):
                p_vals = lams_f[mask] + (1.0 - lams_f[mask]) * q
                idx = np.argmin(p_vals)
                if p_vals[idx] < best_m:
                    best_m = float(p_vals[idx])
                    best_m_cfg = (round(float(q), 4), round(float(lams_f[mask][idx]), 4))
        # 2-stage (delta_0 + cont-Moffat)
        best_2s = best_m
        best_2s_cfg = (0.0, best_m_cfg[0], best_m_cfg[1]) if best_m_cfg else None
        for w in ws_f[1:]:
            if w >= best_2s: break
            z_w = H_rho_s(w, w, rho0)
            p00_w = 1.0 - z_w
            p01_w = z_w - w
            for q in qs_f[::2]:
                hq = h_bin(q)
                hz_i = h_bin(2*q - q*q)
                hz_h = h_bin(H_rho_s(q, q, rho0))
                p_tail = (1.0 - w) * (lams_f + (1.0 - lams_f) * q)
                p_max = np.maximum(w, p_tail)
                cand = p_max < best_2s
                if not np.any(cand): continue
                l_sub = lams_f[cand]
                a_sub = a00_f[cand]
                H_A = (1.0 - w) * (1.0 - l_sub) * hq
                H_i = (1.0 - w)**2 * (1.0 - l_sub)**2 * hz_i + 2 * w * (1.0 - w) * (1.0 - l_sub) * hq
                H_h = p00_w * a_sub * hz_h + 2 * p01_w * (1.0 - l_sub) * hq
                val = w0 * (H_i - H_A) + (1.0 - w0) * (H_h - H_A)
                hit = val <= 0.0
                if np.any(hit):
                    pm_hit = p_max[cand][hit]
                    idx = np.argmin(pm_hit)
                    best_2s = float(pm_hit[idx])
                    best_2s_cfg = (round(float(w),3), round(float(q),3), round(float(l_sub[hit][idx]),3))
        print(f"  w0={w0:.2f}: Bern={p_bern:.5f}  cont-Moffat={best_m:.6f} {best_m_cfg}  2-stage={best_2s:.6f} {best_2s_cfg}", flush=True)
