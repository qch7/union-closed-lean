import math
import torch
import numpy as np

torch.set_default_dtype(torch.float64)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def solve_adv(coupling, K_fib=4, M_pts=6, batch=40, steps=600, lr=0.05):
    torch.manual_seed(0)
    uw = torch.randn(batch, K_fib, requires_grad=True)
    uq = torch.randn(batch, K_fib, M_pts, requires_grad=True)
    # Seed x_grid nicely across [0, 1]
    ux_init = torch.linspace(-5.0, 3.0, M_pts).unsqueeze(0).repeat(batch, 1) + 0.8 * torch.randn(batch, M_pts)
    ux = ux_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([uw, uq, ux], lr=lr)

    for step in range(steps):
        opt.zero_grad()
        w = torch.softmax(uw, dim=-1)             # (B, K)
        q = torch.softmax(uq, dim=-1)             # (B, K, M)
        x = torch.sigmoid(ux)                     # (B, M)
        mu = torch.einsum('bk,bkm->bm', w, q)     # (B, M)
        p = (mu * x).sum(dim=-1)                  # (B,)
        hv = h_t(x)                               # (B, M)
        H = (mu * hv).sum(dim=-1).clamp(min=1e-9) # (B,)

        X = x.unsqueeze(2)                        # (B, M, 1)
        Y = x.unsqueeze(1)                        # (B, 1, M)
        K_ind = h_t(X + Y - X * Y)                # (B, M, M)
        ind_val = torch.einsum('bm,bmn,bn->b', mu, K_ind, mu) / H

        # J = sum_k w_k q_k q_k^T
        J = torch.einsum('bk,bkm,bkn->bmn', w, q, q)
        if coupling == "opt":
            r = torch.clamp(torch.full_like(X + Y, 0.5), min=torch.maximum(X, Y), max=torch.minimum(torch.ones_like(X + Y), X + Y))
        elif coupling == "adiag":
            a = torch.zeros_like(x)
            num = (2.0 * x - x * x - 0.5).clamp(min=0.0)
            den = (x - x * x).clamp(min=1e-9)
            a = torch.where(x >= 0.5, torch.ones_like(x), torch.sqrt((num / den).clamp(0.0, 1.0)))
            Ax = a.unsqueeze(2)
            Ay = a.unsqueeze(1)
            r = (X + Y - X * Y) - Ax * Ay * (torch.minimum(X, Y) - X * Y)
        else:
            th = float(coupling)
            r = th * torch.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y)
        mix_val = (J * h_t(r)).sum(dim=(1, 2)) / H

        # Penalty on violations (ind_val > 1 or mix_val > 1)
        lam_pen = 50.0 if step < 300 else 500.0
        pen = lam_pen * (torch.relu(ind_val - 1.0)**2 + torch.relu(mix_val - 1.0)**2)
        # Also penalize tiny H
        pen = pen + 10.0 * torch.relu(1e-3 - H)**2
        loss = (p + pen).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        w = torch.softmax(uw, dim=-1)
        q = torch.softmax(uq, dim=-1)
        x = torch.sigmoid(ux)
        mu = torch.einsum('bk,bkm->bm', w, q)
        p = (mu * x).sum(dim=-1)
        H = (mu * h_t(x)).sum(dim=-1)
        X, Y = x.unsqueeze(2), x.unsqueeze(1)
        ind_val = torch.einsum('bm,bmn,bn->b', mu, h_t(X + Y - X * Y), mu) / H
        J = torch.einsum('bk,bkm,bkn->bmn', w, q, q)
        if coupling == "opt":
            r = torch.clamp(torch.full_like(X + Y, 0.5), min=torch.maximum(X, Y), max=torch.minimum(torch.ones_like(X + Y), X + Y))
        elif coupling == "adiag":
            num = (2.0 * x - x * x - 0.5).clamp(min=0.0)
            den = (x - x * x).clamp(min=1e-9)
            a = torch.where(x >= 0.5, torch.ones_like(x), torch.sqrt((num / den).clamp(0.0, 1.0)))
            r = (X + Y - X * Y) - a.unsqueeze(2) * a.unsqueeze(1) * (torch.minimum(X, Y) - X * Y)
        else:
            th = float(coupling)
            r = th * torch.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y)
        mix_val = (J * h_t(r)).sum(dim=(1, 2)) / H
        feas = (ind_val <= 1.0005) & (mix_val <= 1.0005) & (H > 1e-4)
        if feas.any():
            idxs = torch.where(feas)[0]
            best_i = idxs[torch.argmin(p[idxs])].item()
            print(f"[{str(coupling):7s}] min p = {p[best_i]:.8f} | ind={ind_val[best_i]:.6f}, mix={mix_val[best_i]:.6f}, H={H[best_i]:.5f}", flush=True)
            # Print sorted support with weight > 0.01
            xi = x[best_i].numpy()
            mui = mu[best_i].numpy()
            order = np.argsort(xi)
            supp = [(round(float(xi[j]), 4), round(float(mui[j]), 4)) for j in order if mui[j] > 0.005]
            print(f"          mu support (x, prob): {supp}", flush=True)
            # Also check if fibers are deterministic (X=Y) or spread:
            wi = w[best_i].numpy()
            qi = q[best_i].numpy()
            fibs = []
            for k in range(K_fib):
                if wi[k] > 0.01:
                    fk = [(round(float(xi[j]), 4), round(float(qi[k, j]), 3)) for j in order if qi[k, j] > 0.02]
                    fibs.append((round(float(wi[k]), 4), fk))
            print(f"          fibers (w_k, [(x,q)]): {fibs}", flush=True)
        else:
            print(f"[{str(coupling):7s}] no feasible point found!", flush=True)

for c in [0.05, 0.105, 0.20, 0.35, 0.50, 0.75, 1.0, "adiag", "opt"]:
    solve_adv(c)
