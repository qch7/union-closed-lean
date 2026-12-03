import torch
import numpy as np
import math, time

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def causal_optimal_coupling_batched(mu, n, mode="max_h"):
    """
    mu: (R, 2^n) distribution on {0,1}^n.
    Sequentially couple (A_k, B_k) for k = 0, ..., n-1 (MSB to LSB or LSB to MSB).
    At step k, given prefix (a_pref, b_pref) of length k:
      x = P_mu(A_k = 1 | A_<k = a_pref)
      y = P_mu(B_k = 1 | B_<k = b_pref)
    Choose z = P(A_k | B_k = 1 | a_pref, b_pref) in [max(x, y), min(x+y, 1)]:
      - mode == "max_h": z = clamp(0.5, min=max(x,y), max=min(x+y, 1))
      - mode == "comonotone_above_half": if max(x,y) > 0.5: max(x,y), else independent x+y-xy
      - mode == "pure_anti": min(x+y, 1)
    Then joint probs of (A_k, B_k) given (a_pref, b_pref):
      p11 = x + y - z
      p10 = z - y
      p01 = z - x
      p00 = 1 - z
    Returns:
      H_C: exact H(A | B)  (shape R)
      H_lb: sum_k E[h(z_k)] chain-rule lower bound  (shape R)
      H_A: H(A)  (shape R)
    """
    R, N = mu.shape
    # Precompute conditional probabilities x_k(pref) for each bit k = 0..n-1 (from bit 0 to n-1)
    # Represent mu as (R, 2, 2, ..., 2)
    # Wait: even simpler! Maintain joint distribution P_joint of (A_<k, B_<k) of shape (R, 2^k, 2^k)!
    # For n <= 5, 2^n = 32, so (R, 32, 32) is TINY (only 1024 entries per restart)!!
    P_joint = torch.ones((R, 1, 1), dtype=torch.float64)
    H_lb = torch.zeros(R, dtype=torch.float64)

    # Reshape mu to compute prefix marginals easily:
    # Let bit k be the k-th bit from MSB (so at step k, prefix has index p in 0..2^k-1,
    # and extending by bit b gives 2*p + b).
    for k in range(n):
        K = 1 << k
        # Marginal of mu on first k+1 bits: reshape (R, 2*K, N // (2*K)) and sum last dim
        mu_k1 = mu.view(R, 2 * K, N // (2 * K)).sum(dim=2) # (R, 2*K)
        mu_k1 = mu_k1.view(R, K, 2) # (R, K, 2): [r, pref, bit]
        mu_k = mu_k1.sum(dim=2) # (R, K)
        denom = torch.where(mu_k > 1e-15, mu_k, torch.ones_like(mu_k))
        q = mu_k1[:, :, 1] / denom # (R, K): P(bit_k = 1 | pref)

        # Broadcast x = q[:, :, None] (R, K, 1), y = q[:, None, :] (R, 1, K)
        x = q[:, :, None].expand(R, K, K)
        y = q[:, None, :].expand(R, K, K)

        z_lo = torch.maximum(x, y)
        z_hi = torch.clamp(x + y, max=1.0)
        if mode == "max_h":
            z = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
        elif mode == "half_or_ind":
            z_ind = x + y - x * y
            z = torch.where(z_lo >= 0.5, z_lo, z_ind)
        elif mode == "anti":
            z = z_hi
        else:
            raise ValueError(mode)

        H_lb = H_lb + torch.sum(P_joint * h_bin_t(z), dim=(1, 2))

        p00 = torch.clamp(1.0 - z, min=0.0)
        p01 = torch.clamp(z - x, min=0.0)
        p10 = torch.clamp(z - y, min=0.0)
        p11 = torch.clamp(x + y - z, min=0.0)

        # Build next P_joint of shape (R, K, 2, K, 2) -> (R, 2K, 2K)
        P_next = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
        P_next[:, :, 0, :, 0] = P_joint * p00
        P_next[:, :, 0, :, 1] = P_joint * p01
        P_next[:, :, 1, :, 0] = P_joint * p10
        P_next[:, :, 1, :, 1] = P_joint * p11
        P_joint = P_next.reshape(R, 2 * K, 2 * K)

    # Now P_joint has shape (R, N, N) = P(A=a, B=b)!
    # Compute exact distribution of C = A | B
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

# Sanity check: check marginals of A and B from P_joint == mu!
torch.manual_seed(0)
mu_test = torch.softmax(torch.randn(3, 8, dtype=torch.float64), dim=1)
H_C, H_lb, H_A = causal_optimal_coupling_batched(mu_test, 3, "max_h")
print(f"Sanity check (n=3): H_C={H_C.tolist()}, H_lb={H_lb.tolist()}, H_A={H_A.tolist()}", flush=True)
assert torch.all(H_C >= H_lb - 1e-9), "H_C must be >= H_lb!"

# Now search for MINIMUM max_p where H_C <= H_A (and separately where H_lb <= H_A) for n=2, 3, 4, 5!
for mode in ["max_h"]:
    print(f"\n=== Searching worst-case mu for causal coupling ({mode}) ===", flush=True)
    for target in ["H_lb", "H_C"]:
        print(f"--- Target: {target} <= H_A ---", flush=True)
        for n in [2, 3, 4, 5]:
            N = 1 << n
            M = marginals_matrix(n)
            R = 64 if n <= 4 else 32
            steps = 1200 if n <= 4 else 800
            torch.manual_seed(900 + n)
            logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([logits], lr=0.06)
            for step in range(steps):
                opt.zero_grad()
                mu = torch.softmax(logits, dim=1)
                H_C, H_lb, H_A = causal_optimal_coupling_batched(mu, n, mode)
                gap = (H_lb - H_A) if target == "H_lb" else (H_C - H_A)
                ngap = gap / torch.clamp(H_A, min=0.05)
                margs = mu @ M.T
                max_p = torch.max(margs, dim=1).values
                w_pen = 50.0 if step < steps//3 else (500.0 if step < 2*steps//3 else 5000.0)
                pen = w_pen * torch.relu(ngap + 1e-5) ** 2
                pen_H = 50.0 * torch.relu(0.1 - H_A) ** 2
                loss = torch.sum(max_p + pen + pen_H)
                loss.backward()
                opt.step()
            with torch.no_grad():
                mu = torch.softmax(logits, dim=1)
                H_C, H_lb, H_A = causal_optimal_coupling_batched(mu, n, mode)
                gap = (H_lb - H_A) if target == "H_lb" else (H_C - H_A)
                ngap = gap / H_A
                margs = mu @ M.T
                max_p = torch.max(margs, dim=1).values
                valid = (ngap <= 1e-4) & (H_A > 0.1)
                if not torch.any(valid):
                    print(f"  n={n}: NO counterexample found! min ngap = {ngap.min().item():+.6f}", flush=True)
                else:
                    mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                    idx = torch.argmin(mp_v).item()
                    print(f"  n={n}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, H_C-H_A={H_C[idx].item()-H_A[idx].item():+.5f}, H_lb-H_A={H_lb[idx].item()-H_A[idx].item():+.5f})", flush=True)
                    mu_b = mu[idx].numpy()
                    supp = [(bin(x)[2:].zfill(n), round(float(mu_b[x]), 4)) for x in range(N) if mu_b[x] > 2e-3]
                    print(f"       margs={np.round(margs[idx].numpy(), 4)}, supp={supp[:8]}", flush=True)
