import math
import torch
import numpy as np

torch.set_default_dtype(torch.float64)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def r_adiag_t(x):
    # Smoothly differentiable version of a_diag(x)
    # a^2(x) = clamp((2x - x^2 - 0.5) / (x - x^2), 0, 1) for x < 0.5, 1 for x >= 0.5
    X = x.unsqueeze(2)
    Y = x.unsqueeze(1)
    num = (2.0 * x - x * x - 0.5).clamp(min=0.0)
    den = (x - x * x).clamp(min=1e-9)
    a2 = torch.where(x >= 0.5, torch.ones_like(x), (num / den).clamp(0.0, 1.0))
    a = torch.sqrt(a2 + 1e-14)
    return (X + Y - X * Y) - a.unsqueeze(2) * a.unsqueeze(1) * (torch.minimum(X, Y) - X * Y)

# Check exact 2-point extremizer (1-q)*delta_x + q*delta_1 for EVERY coupling first!
print("=== Exact 1-fiber 2-point extremizer (1-q)*delta_x + q*delta_1 ===")
xs = np.linspace(0.01, 0.99, 2000)
def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

for name, r_xx in [
    ("indep (th=0)", 2*xs - xs**2),
    ("mix(0.05)", 0.05*xs + 0.95*(2*xs - xs**2)),
    ("mix(0.105)", 0.105*xs + 0.895*(2*xs - xs**2)),
    ("mix(0.15)", 0.15*xs + 0.85*(2*xs - xs**2)),
    ("mix(0.20)", 0.20*xs + 0.80*(2*xs - xs**2)),
    ("mix(0.35)", 0.35*xs + 0.65*(2*xs - xs**2)),
    ("adiag / opt", np.clip(0.5, xs, 2*xs - xs**2)),
]:
    # Need (1-q)*h(2x-x^2)/h(x) <= 1 AND (1-q)*h(r_xx)/h(x) <= 1
    # => 1 - q <= h(x) / max(h(2x-x^2), h(r_xx))
    # => p = 1 - (1-q)(1-x) >= 1 - (1-x)*h(x) / max(h(2x-x^2), h(r_xx))
    den = np.maximum(h_np(2*xs - xs**2), h_np(r_xx))
    # Also 1-q <= 1, so 1-q = min(1, h(x)/den)
    one_m_q = np.minimum(1.0, h_np(xs) / den)
    p_vals = 1.0 - one_m_q * (1.0 - xs)
    # Only valid where h(x)/den <= 1 (or if > 1 then q=0 gives p=x which violates?)
    # Wait: if h(x)/den > 1, then q=0 satisfies both ratios < 1, giving p = x!
    # Check: for x > 0.381966, h(2x-x^2) < h(x), and for adiag h(r_xx) = 1 >= h(x), so h(x)/den <= 1!
    idx = int(np.argmin(p_vals))
    print(f"  {name:15s}: min p = {p_vals[idx]:.8f} at x={xs[idx]:.5f}, q={1-one_m_q[idx]:.5f}")

# Now brutal multi-fiber adversary search WITH explicit x=0 and x=1 anchor points!
print("\n=== Brutal multi-fiber cond-iid adversary audit (x includes 0, 1 + 6 free pts, K=6 fibers, 80 restarts) ===")
def audit_coupling(name, mode, K_fib=6, M_free=6, batch=80, steps=1200):
    torch.manual_seed(123)
    M = M_free + 2  # pt 0 = 0.0, pt -1 = 1.0
    uw = torch.randn(batch, K_fib, requires_grad=True)
    uq = torch.randn(batch, K_fib, M, requires_grad=True)
    # Seed half the batch with diverse x, half near 0.31-0.5
    ux_init = torch.linspace(-2.0, 1.5, M_free).unsqueeze(0).repeat(batch, 1) + 1.0 * torch.randn(batch, M_free)
    ux = ux_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([uw, uq, ux], lr=0.04)

    zeros = torch.zeros(batch, 1)
    ones = torch.ones(batch, 1)

    for step in range(steps):
        opt.zero_grad()
        w = torch.softmax(uw, dim=-1)
        q = torch.softmax(uq, dim=-1)
        x_free = torch.sigmoid(ux)
        x = torch.cat([zeros, x_free, ones], dim=-1)  # (B, M)
        mu = torch.einsum('bk,bkm->bm', w, q)
        p = (mu * x).sum(dim=-1)
        hv = torch.where((x <= 1e-11) | (x >= 1.0 - 1e-11), torch.zeros_like(x), h_t(x))
        H = (mu * hv).sum(dim=-1).clamp(min=1e-9)

        X, Y = x.unsqueeze(2), x.unsqueeze(1)
        uv_c = X + Y - X * Y
        K_ind = torch.where((uv_c <= 1e-11) | (uv_c >= 1.0 - 1e-11), torch.zeros_like(uv_c), h_t(uv_c))
        ind_val = torch.einsum('bm,bmn,bn->b', mu, K_ind, mu) / H

        J = torch.einsum('bk,bkm,bkn->bmn', w, q, q)
        if mode == "adiag":
            r = r_adiag_t(x)
        elif mode == "opt":
            r = torch.clamp(torch.full_like(uv_c, 0.5), min=torch.maximum(X, Y), max=torch.minimum(torch.ones_like(uv_c), X + Y))
        else:
            th = float(mode)
            r = th * torch.maximum(X, Y) + (1.0 - th) * uv_c
        hr = torch.where((r <= 1e-11) | (r >= 1.0 - 1e-11), torch.zeros_like(r), h_t(r))
        mix_val = (J * hr).sum(dim=(1, 2)) / H

        # Augmented penalty schedule
        lam_pen = 50.0 if step < 400 else (400.0 if step < 800 else 3000.0)
        pen = lam_pen * (torch.relu(ind_val - 1.0)**2 + torch.relu(mix_val - 1.0)**2)
        pen = pen + 100.0 * torch.relu(1e-3 - H)**2
        loss = (p + pen).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        w = torch.softmax(uw, dim=-1)
        q = torch.softmax(uq, dim=-1)
        x = torch.cat([zeros, torch.sigmoid(ux), ones], dim=-1)
        mu = torch.einsum('bk,bkm->bm', w, q)
        p = (mu * x).sum(dim=-1)
        hv = torch.where((x <= 1e-11) | (x >= 1.0 - 1e-11), torch.zeros_like(x), h_t(x))
        H = (mu * hv).sum(dim=-1)
        X, Y = x.unsqueeze(2), x.unsqueeze(1)
        uv_c = X + Y - X * Y
        K_ind = torch.where((uv_c <= 1e-11) | (uv_c >= 1.0 - 1e-11), torch.zeros_like(uv_c), h_t(uv_c))
        ind_val = torch.einsum('bm,bmn,bn->b', mu, K_ind, mu) / H
        J = torch.einsum('bk,bkm,bkn->bmn', w, q, q)
        if mode == "adiag":
            r = r_adiag_t(x)
        elif mode == "opt":
            r = torch.clamp(torch.full_like(uv_c, 0.5), min=torch.maximum(X, Y), max=torch.minimum(torch.ones_like(uv_c), X + Y))
        else:
            th = float(mode)
            r = th * torch.maximum(X, Y) + (1.0 - th) * uv_c
        hr = torch.where((r <= 1e-11) | (r >= 1.0 - 1e-11), torch.zeros_like(r), h_t(r))
        mix_val = (J * hr).sum(dim=(1, 2)) / H

        feas = (ind_val <= 1.0001) & (mix_val <= 1.0001) & (H > 1e-3)
        if feas.any():
            idxs = torch.where(feas)[0]
            bi = idxs[torch.argmin(p[idxs])].item()
            # Compute Cov_G(p_G, H_G)
            p_g = (q[bi] * x[bi]).sum(dim=-1)
            H_g = (q[bi] * hv[bi]).sum(dim=-1)
            cov_g = float(((w[bi] * p_g * H_g).sum() - p[bi] * H[bi]).item())
            print(f"  [{name:12s}] min p = {p[bi]:.8f} | ind={ind_val[bi]:.6f}, mix={mix_val[bi]:.6f}, H={H[bi]:.5f}, Cov_G={cov_g:+.6f}", flush=True)
            xi = x[bi].numpy(); mui = mu[bi].numpy()
            order = np.argsort(xi)
            supp = [(round(float(xi[j]), 4), round(float(mui[j]), 4)) for j in order if mui[j] > 0.003]
            print(f"     mu: {supp}", flush=True)
        else:
            print(f"  [{name:12s}] NO FEASIBLE POINT FOUND", flush=True)

for nm, md in [("mix(0.105)", 0.105), ("mix(0.15)", 0.15), ("mix(0.25)", 0.25), ("adiag", "adiag"), ("opt", "opt")]:
    audit_coupling(nm, md)
