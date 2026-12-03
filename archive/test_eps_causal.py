import math, numpy as np
import torch

def h_bin(q):
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)

print("=== 1. Exact K-gate threshold for eps-causal coupling with phi(x) = x (fixed worst-case order!) ===")
qs = np.linspace(1e-5, 0.4999, 10000)
p_vals = []
for q in qs:
    hq = h_bin(q)
    lg = math.log2((1.0 - q) / q)
    # (1-p)*q*lg = (p-q)*hq  =>  p*(hq + q*lg) = q*(hq + lg)
    p = q * (hq + lg) / (hq + q * lg)
    p_vals.append((p, q))
min_p, min_q = min(p_vals)
print(f"phi(x)=x: min p over q in (0, 0.5) = {min_p:.8f} at q = {min_q:.6f}!")
for q in [0.001, 0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.49]:
    hq = h_bin(q)
    lg = math.log2((1.0 - q) / q)
    p = q * (hq + lg) / (hq + q * lg)
    print(f"  q={q:.3f}: p_crit = {p:.6f}")

print("\n=== 2. Check optimal phi(x) = x^a * (0.5 - x)^b on K-gate! ===")
for a in [0.5, 0.8, 1.0, 1.2]:
    for b in [0.0, 0.2, 0.5]:
        # Note: need sup_{lam0 <= Lam} phi(lam0)/lam0 * Lam * h(q) < (1-Lam)*phi(q)*lg
        # For a < 1, phi(lam0)/lam0 -> +inf as lam0 -> 0! So MUST have a >= 1!
        if a < 1.0:
            continue
        # For a >= 1, sup_{lam0 <= Lam} phi(lam0)/lam0 = max_{x in (0, Lam]} x^{a-1}*(0.5-x)^b
        best = 1.0
        for q in np.linspace(0.001, 0.499, 1000):
            hq = h_bin(q)
            lg = math.log2((1.0 - q) / q)
            phi_q = (q ** a) * ((0.5 - q) ** b)
            # binary search p in (q, 0.5)
            lo, hi = q, 0.5
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                Lam = (mid - q) / (1.0 - q)
                # sup_{lam0 in (0, Lam]} lam0^{a-1}*(0.5-lam0)^b
                # max of x^{a-1}*(0.5-x)^b is at x* = 0.5*(a-1)/(a-1+b) if a>1 else 0
                if a == 1.0:
                    sup_r = 0.5 ** b
                else:
                    xstar = min(Lam, 0.5 * (a - 1.0) / (a - 1.0 + b)) if (a - 1.0 + b) > 0 else Lam
                    sup_r = (xstar ** (a - 1.0)) * ((0.5 - xstar) ** b)
                if (1.0 - Lam) * phi_q * lg > sup_r * Lam * hq:
                    lo = mid
                else:
                    hi = mid
            if lo < best:
                best = lo
        print(f"  phi(x) = x^{a} * (0.5-x)^{b}: min p_crit = {best:.6f}")

print("\n=== 3. WAIT A SECOND! Test EXACT eps -> 0^+ causal coupling (phi(x) = x, independent or optimal post-split!) on ALL mu on {0,1}^n (n=2,3,4,5)!! ===")
def eval_eps_causal_batched(mu, n, gamma=1e-3, post_mode="max_h"):
    """
    Evaluate exact H_C and H_lb for small-gamma causal coupling:
    On diagonal (a_pref == b_pref): z = min(0.5, x + gamma * x) if x < 0.5 else x.
    Off diagonal (a_pref != b_pref):
      - post_mode == "max_h": z = clamp(0.5, min=max(x,y), max=min(x+y, 1))
      - post_mode == "indep": z = x + y - x*y
      - post_mode == "comonotone": z = max(x, y)
    """
    R, N = mu.shape
    P_joint = torch.ones((R, 1, 1), dtype=torch.float64)
    H_lb = torch.zeros(R, dtype=torch.float64)
    for k in range(n):
        K = 1 << k
        mu_k1 = mu.view(R, 2 * K, N // (2 * K)).sum(dim=2).view(R, K, 2)
        mu_k = mu_k1.sum(dim=2)
        denom = torch.where(mu_k > 1e-15, mu_k, torch.ones_like(mu_k))
        q = mu_k1[:, :, 1] / denom
        x = q[:, :, None].expand(R, K, K)
        y = q[:, None, :].expand(R, K, K)
        z_lo = torch.maximum(x, y)
        z_hi = torch.clamp(x + y, max=1.0)
        if post_mode == "max_h":
            z_off = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
        elif post_mode == "indep":
            z_off = x + y - x * y
        elif post_mode == "comonotone":
            z_off = z_lo
        z_diag = torch.where(x < 0.5, torch.minimum(torch.full_like(x, 0.5), x + gamma * x), x)
        eye = torch.eye(K, dtype=torch.bool)[None, :, :]
        z = torch.where(eye, z_diag, z_off)

        xc = torch.clamp(z, 1e-12, 1.0 - 1e-12)
        hz = -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)
        H_lb = H_lb + torch.sum(P_joint * hz, dim=(1, 2))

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

    a_grid, b_grid = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    c_flat = torch.tensor((a_grid | b_grid).ravel(), dtype=torch.long)
    P_C = torch.zeros((R, N), dtype=torch.float64)
    P_C.index_add_(1, c_flat, P_joint.view(R, N * N))
    P_C_safe = torch.clamp(P_C, min=1e-15)
    H_C = -torch.sum(P_C * torch.log2(P_C_safe), dim=1)
    mu_safe = torch.clamp(mu, min=1e-15)
    H_A = -torch.sum(mu * torch.log2(mu_safe), dim=1)
    return H_C, H_lb, H_A

def marginals_matrix(n):
    N = 1 << n
    M = np.zeros((n, N), dtype=np.float64)
    for x in range(N):
        for i in range(n):
            if (x >> (n - 1 - i)) & 1:
                M[i, x] = 1.0
    return torch.tensor(M, dtype=torch.float64)

for post_mode in ["max_h", "comonotone"]:
    print(f"\n--- eps-causal (gamma=1e-3, post={post_mode}): min max_p where H_lb <= H_A ---", flush=True)
    for n in [2, 3, 4]:
        N = 1 << n
        M = marginals_matrix(n)
        R = 64
        steps = 1200
        torch.manual_seed(300 + n)
        logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu = torch.softmax(logits, dim=1)
            H_C, H_lb, H_A = eval_eps_causal_batched(mu, n, gamma=1e-3, post_mode=post_mode)
            ngap = (H_lb - H_A) / (1e-3 * torch.clamp(H_A, min=0.05))
            margs = mu @ M.T
            max_p = torch.max(margs, dim=1).values
            w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
            pen = w_pen * torch.relu(ngap + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.1 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu = torch.softmax(logits, dim=1)
            H_C, H_lb, H_A = eval_eps_causal_batched(mu, n, gamma=1e-3, post_mode=post_mode)
            ngap = (H_lb - H_A) / (1e-3 * H_A)
            margs = mu @ M.T
            max_p = torch.max(margs, dim=1).values
            valid = (ngap <= 1e-3) & (H_A > 0.1)
            if not torch.any(valid):
                print(f"  n={n}: NO counterexample! min ngap={ngap.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  n={n}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, (H_lb-H_A)/(eps*H)={ngap[idx].item():+.5f}, (H_C-H_A)/(eps*H)={(H_C[idx]-H_A[idx]).item()/(1e-3*H_A[idx].item()):+.5f})", flush=True)
                mu_b = mu[idx].numpy()
                supp = [(bin(x)[2:].zfill(n), round(float(mu_b[x]), 4)) for x in range(N) if mu_b[x] > 2e-3]
                print(f"       margs={np.round(margs[idx].numpy(), 4)}, supp={supp[:8]}", flush=True)
