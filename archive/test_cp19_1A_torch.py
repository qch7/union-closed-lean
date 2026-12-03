import math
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
# FAST PYTORCH TEST 1A: Exact min E[X] over ALL cond-iid (mu, J) with
#   J = sum_g alpha_g (nu_g x nu_g)  (automatically mu x mu <= J <= diag(mu)!)
# ==============================================================================
print("=== TEST 1A (PyTorch exact): Single-letter min E[X] over ALL cond-iid (mu, J) ===", flush=True)

def solve_1A(G=4, K=6, thetas=(th_star,), g2_on=True, restarts=25, steps=500):
    torch.manual_seed(1901)
    best_p = 1.0; best_sol = None
    for r in range(restarts):
        zx = torch.randn(K) * 1.5
        if r == 0:
            xs0 = torch.tensor([0.001, 0.25, 0.296, 0.383, 0.65, 0.999][:K])
            zx = torch.log(xs0 / (1.0 - xs0))
        elif r == 1:
            xs0 = torch.tensor([0.001, 0.15, 0.31, 0.45, 0.80, 0.999][:K])
            zx = torch.log(xs0 / (1.0 - xs0))
        za = torch.randn(G) * 0.5
        znu = torch.randn(G, K) * 1.5
        zx.requires_grad_(True); za.requires_grad_(True); znu.requires_grad_(True)
        opt = torch.optim.Adam([zx, za, znu], lr=0.06)
        for st in range(steps):
            opt.zero_grad()
            x = torch.sigmoid(zx)
            alpha = torch.softmax(za, dim=0)
            nu = torch.softmax(znu, dim=1)
            mu = alpha @ nu
            J = (nu.T * alpha) @ nu
            hx = h_t(x)
            H = torch.dot(mu, hx)
            p = torch.dot(mu, x)
            viol = torch.relu(0.05 - H)
            W0 = torch.outer(mu, mu)
            E0 = torch.sum(W0 * h_t(x[:, None] + x[None, :] - x[:, None] * x[None, :]))
            viol = viol + torch.relu(E0 - H)
            for th in thetas:
                Eth = torch.sum(J * h_t(r_th_t(x[:, None], x[None, :], th)))
                viol = viol + torch.relu(Eth - H)
            if g2_on:
                v2 = torch.dot(mu, (1.0 - x) * hx) - (1.0 - c42) * H
                viol = viol + torch.relu(v2)
            pen = 50.0 + 1000.0 * (st / steps)
            loss = p + pen * viol + 50000.0 * viol * viol
            loss.backward()
            opt.step()
        with torch.no_grad():
            x = torch.sigmoid(zx); alpha = torch.softmax(za, dim=0); nu = torch.softmax(znu, dim=1)
            mu = alpha @ nu; J = (nu.T * alpha) @ nu; hx = h_t(x)
            H = float(torch.dot(mu, hx)); p = float(torch.dot(mu, x))
            W0 = torch.outer(mu, mu)
            v = max(0.0, 0.05 - H)
            v += max(0.0, float(torch.sum(W0 * h_t(x[:, None] + x[None, :] - x[:, None] * x[None, :]))) - H)
            for th in thetas:
                v += max(0.0, float(torch.sum(J * h_t(r_th_t(x[:, None], x[None, :], th)))) - H)
            if g2_on:
                v += max(0.0, float(torch.dot(mu, (1.0 - x) * hx)) - (1.0 - c42) * H)
            if v < 1e-6 and p < best_p:
                best_p = p
                df = float(torch.trace(J) - torch.sum(mu**2)) / max(1e-12, float(1.0 - torch.sum(mu**2)))
                best_sol = (H, x.numpy(), mu.numpy(), df, v)
    return best_p, best_sol

for label, ths, g2 in [
    ("SANITY: G1(0, th*) ONLY, cond-iid J",         (th_star,), False),
    ("G1(0, th*) + G2(Thm42), cond-iid J",          (th_star,), True),
    ("G1(0, 0.05, th*, 0.25) + G2, cond-iid J",     (0.05, th_star, 0.25), True),
    ("G1(all th in [0,1]) + G2, cond-iid J",        tuple(np.linspace(0.05, 0.95, 10)), True),
]:
    pb, sol = solve_1A(G=5, K=6, thetas=ths, g2_on=g2, restarts=20, steps=450)
    if sol:
        H, x, mu, df, v = sol
        idx = np.argsort(x); x = x[idx]; mu = mu[idx]; keep = mu > 1e-3
        print(f"  {label:42s} | min p = {pb:.8f} | H={H:.4f} | diag_frac={df:.3f}", flush=True)
        print(f"     x={np.round(x[keep], 5)}  mu={np.round(mu[keep], 5)}", flush=True)
