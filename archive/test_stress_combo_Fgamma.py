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

def F_zclamp_np(x, y, gamma):
    z_lo = np.maximum(x, y)
    z_ind = x + y - x * y
    z_star = np.minimum(z_ind, np.maximum(0.5, z_lo))
    return (1.0 - gamma) * z_lo + gamma * z_star

# ============================================================
# TEST 1: Single-bit Bern(p) threshold for w0*indep + (1-w0)*F_gamma
# ============================================================
print("=== TEST 1: Single-bit Bern(p) threshold for w0*indep + (1-w0)*F_gamma ===", flush=True)
ps = np.linspace(0.38, 0.499, 1200)
for gamma in [0.6, 0.7, 0.8]:
    row = []
    for w0 in [0.1, 0.2, 0.3, 0.4, 0.5]:
        g_ind = np.array([h_bin(2*p - p*p) - h_bin(p) for p in ps])
        g_fg  = np.array([h_bin(float(F_zclamp_np(p, p, gamma))) - h_bin(p) for p in ps])
        comb = w0 * g_ind + (1.0 - w0) * g_fg
        neg = np.where(comb <= 0)[0]
        p_zero = ps[neg[0]] if len(neg) > 0 else 0.5
        row.append(f"w0={w0:.1f}:{p_zero:.5f}")
    print(f"  gamma={gamma:.1f}: " + "  ".join(row), flush=True)

# ============================================================
# TEST 2: Exact unconstrained finite-n distributions on {0,1}^n!
# ============================================================
print("\n=== TEST 2: Exact unconstrained n-bit distributions on {0,1}^n (R=120 starts) ===", flush=True)

def eval_general_nbit(mu, n, gamma):
    """
    mu: (R, 2^n) probability simplex on {0,1}^n.
    Computes EXACT:
      H_A = H(mu)
      H_ind = sum_{k=0}^{n-1} E_{A,B~indep}[h(x_k + y_k - x_k*y_k)]
      H_fg  = sum_{k=0}^{n-1} E_{A,B~F_gamma}[h(F_gamma(x_k, y_k))]
      max_p = max_k P(A_k = 1)
    Note: H_ind is the exact Gilmer-type independent-coupling conditional lower bound sum_k E[h(X_k+Y_k-X_kY_k)]!
    (Wait: for actual H(A u B), H(A u B) >= H_ind_lb = sum_k E[h(X_k+Y_k-X_kY_k)], which is ALREADY valid!)
    Let's ALSO compute exact H(A u B) under independent coupling for comparison!
    """
    R, N = mu.shape
    # Marginals p_k
    mu_bits = mu.view(R, *([2]*n))
    p_list = []
    for k in range(n):
        dims = [d for d in range(1, n+1) if d != k+1]
        p_k = mu_bits.sum(dim=dims)[:, 1] if dims else mu_bits[:, 1]
        p_list.append(p_k)
    max_p = torch.max(torch.stack(p_list, dim=1), dim=1).values

    # Exact H(A)
    mu_c = torch.clamp(mu, min=1e-15)
    H_A = -torch.sum(mu * torch.log2(mu_c), dim=1)

    # Sequential exact chain-rule evaluation of H_ind_lb and H_fg_lb
    P_ind = torch.ones((R, 1, 1), dtype=torch.float64)
    P_fg  = torch.ones((R, 1, 1), dtype=torch.float64)
    H_ind_lb = torch.zeros(R, dtype=torch.float64)
    H_fg_lb  = torch.zeros(R, dtype=torch.float64)

    for k in range(n):
        K = 1 << k
        # Group remaining bits
        rem = N // (2 * K)
        mu_k1 = mu.view(R, 2 * K, rem).sum(dim=2).view(R, K, 2)
        mu_k = mu_k1.sum(dim=2)
        denom = torch.where(mu_k > 1e-15, mu_k, torch.ones_like(mu_k))
        q = mu_k1[:, :, 1] / denom  # (R, K)
        x = q[:, :, None].expand(R, K, K)
        y = q[:, None, :].expand(R, K, K)

        # Indep step
        z_ind = x + y - x * y
        H_ind_lb = H_ind_lb + torch.sum(P_ind * h_bin_t(z_ind), dim=(1, 2))
        if k < n - 1:
            p00_i = (1.0 - x) * (1.0 - y)
            p01_i = (1.0 - x) * y
            p10_i = x * (1.0 - y)
            p11_i = x * y
            Pn_i = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
            Pn_i[:, :, 0, :, 0] = P_ind * p00_i
            Pn_i[:, :, 0, :, 1] = P_ind * p01_i
            Pn_i[:, :, 1, :, 0] = P_ind * p10_i
            Pn_i[:, :, 1, :, 1] = P_ind * p11_i
            P_ind = Pn_i.reshape(R, 2 * K, 2 * K)

        # F_gamma step
        z_fg = F_zclamp_t(x, y, gamma)
        H_fg_lb = H_fg_lb + torch.sum(P_fg * h_bin_t(z_fg), dim=(1, 2))
        if k < n - 1:
            p00 = torch.clamp(1.0 - z_fg, min=0.0)
            p01 = torch.clamp(z_fg - x, min=0.0)
            p10 = torch.clamp(z_fg - y, min=0.0)
            p11 = torch.clamp(x + y - z_fg, min=0.0)
            Pn_f = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
            Pn_f[:, :, 0, :, 0] = P_fg * p00
            Pn_f[:, :, 0, :, 1] = P_fg * p01
            Pn_f[:, :, 1, :, 0] = P_fg * p10
            Pn_f[:, :, 1, :, 1] = P_fg * p11
            P_fg = Pn_f.reshape(R, 2 * K, 2 * K)

    return H_ind_lb, H_fg_lb, H_A, max_p

gamma = 0.70
for mode in ["alone_fg", "max", "combo_0.3", "combo_0.2"]:
    print(f"\n--- Unconstrained finite-n (gamma={gamma}, mode={mode}) ---", flush=True)
    for n in [2, 3, 4, 5]:
        N = 1 << n
        R = 120 if n <= 4 else 60
        steps = 1200 if n <= 4 else 900
        torch.manual_seed(9100 + n)
        logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu = torch.softmax(logits, dim=1)
            H_ind, H_fg, H_A, max_p = eval_general_nbit(mu, n, gamma)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.02)
            g_fg  = (H_fg - H_A) / torch.clamp(H_A, min=0.02)
            if mode == "alone_fg":
                obj = g_fg
            elif mode == "max":
                obj = torch.maximum(g_ind, g_fg)
            elif mode == "combo_0.3":
                obj = 0.3 * g_ind + 0.7 * g_fg
            elif mode == "combo_0.2":
                obj = 0.2 * g_ind + 0.8 * g_fg
            w_pen = 50.0 if step < steps//3 else (500.0 if step < 2*steps//3 else 5000.0)
            pen = w_pen * torch.relu(obj + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.02 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu = torch.softmax(logits, dim=1)
            H_ind, H_fg, H_A, max_p = eval_general_nbit(mu, n, gamma)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=1e-9)
            g_fg  = (H_fg - H_A) / torch.clamp(H_A, min=1e-9)
            if mode == "alone_fg":
                obj = g_fg
            elif mode == "max":
                obj = torch.maximum(g_ind, g_fg)
            elif mode == "combo_0.3":
                obj = 0.3 * g_ind + 0.7 * g_fg
            elif mode == "combo_0.2":
                obj = 0.2 * g_ind + 0.8 * g_fg
            valid = (obj <= 1e-3) & (H_A > 0.02)
            if not torch.any(valid):
                print(f"  n={n}: NO counterexample! min obj={obj.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  n={n}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_fg={g_fg[idx].item():+.5f})", flush=True)
                mv = mu[idx].numpy()
                supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(N) if mv[u] > 1e-2]
                print(f"       top support: {supp[:8]}", flush=True)

# ============================================================
# TEST 3: 3-layer_m distributions!
# ============================================================
print("\n=== TEST 3: 3-layer_m exact evaluation under indep & F_0.70 ===", flush=True)
def eval_3layer(a, b, c, m, gamma=0.70):
    """
    3-layer_m: prob a on 0^m, prob c on 1^m, prob b/m on each weight-1 vector e_k (k=0..m-1).
    Track exact state of A and B sequentially over k=0..m-1!
    States of A after k bits:
      0: saw 0^k so far (could be 0^m, or e_j for j>=k) -> prob weight = a + b*(m-k)/m
         Next bit=1 with prob x_k = (b/m) / (a + b*(m-k)/m)  [Wait: if k==0, also 1^m is possible!]
      Let's be exact!
      At k=0: state = START.
        Next bit=1 with prob c + b/m.
        If bit=1: state = ONE_1 (could be e_0 with prob b/m, or 1^m with prob c).
        If bit=0: state = ALL_0 (could be 0^m with prob a, or e_j for j>=1 with prob b*(m-1)/m).
      At k >= 1:
        If state == ONE_1 (only at k=1): next bit=1 with prob c / (c + b/m).
          If bit=1 -> state = ALL_1 (forever bit=1).
          If bit=0 -> state = DONE_E (forever bit=0).
        If state == ALL_0:
          remaining mass = a + b*(m-k)/m.
          next bit=1 with prob (b/m) / (a + b*(m-k)/m).
          If bit=1 -> state = DONE_E (forever bit=0).
          If bit=0 -> state = ALL_0.
        If state == ALL_1: next bit=1 with prob 1.
        If state == DONE_E: next bit=1 with prob 0.
    Only 4 states: 0=ALL_0 (or START at k=0), 1=ONE_1, 2=ALL_1, 3=DONE_E!
    Exact 4x4 joint state transition for BOTH indep and F_gamma!
    """
    def run_coupling(use_fg):
        # State indices: 0=START/ALL_0, 1=ONE_1, 2=ALL_1, 3=DONE_E
        P = np.zeros((4, 4), dtype=np.float64)
        P[0, 0] = 1.0
        H_lb = 0.0
        for k in range(m):
            if k == 0:
                q = np.array([c + b/m, 0.0, 1.0, 0.0])
            else:
                rem0 = a + b * (m - k) / m
                q0 = (b / m) / rem0 if rem0 > 1e-15 else 0.0
                q1 = c / (c + b/m) if (c + b/m) > 1e-15 else 0.0
                q = np.array([q0, q1, 1.0, 0.0])
            # Transition next_state[s, bit]
            if k == 0:
                nxt = np.array([[0, 1], [3, 2], [3, 2], [3, 3]])
            else:
                nxt = np.array([[0, 3], [3, 2], [3, 2], [3, 3]])
            P_next = np.zeros((4, 4), dtype=np.float64)
            for sA in range(4):
                for sB in range(4):
                    w = P[sA, sB]
                    if w <= 0.0:
                        continue
                    x, y = q[sA], q[sB]
                    z = float(F_zclamp_np(x, y, gamma)) if use_fg else (x + y - x * y)
                    H_lb += w * h_bin(z)
                    p00 = max(0.0, 1.0 - z)
                    p01 = max(0.0, z - x)
                    p10 = max(0.0, z - y)
                    p11 = max(0.0, x + y - z)
                    P_next[nxt[sA, 0], nxt[sB, 0]] += w * p00
                    P_next[nxt[sA, 0], nxt[sB, 1]] += w * p01
                    P_next[nxt[sA, 1], nxt[sB, 0]] += w * p10
                    P_next[nxt[sA, 1], nxt[sB, 1]] += w * p11
            P = P_next
        return H_lb

    H_A = 0.0
    if a > 0: H_A -= a * math.log2(a)
    if c > 0: H_A -= c * math.log2(c)
    if b > 0: H_A -= b * math.log2(b / m)
    p_max = c + b / m
    return run_coupling(False), run_coupling(True), H_A, p_max

for m in [20, 200, 2000]:
    for c in [0.25, 0.35, 0.38, 0.40, 0.45]:
        # Set a=0, b=1-c (hardest case for 3-layer!)
        a = 0.0
        b = 1.0 - c
        hi, hf, ha, pm = eval_3layer(a, b, c, m, gamma=0.70)
        gi = (hi - ha) / ha
        gf = (hf - ha) / ha
        print(f"  3-layer m={m:4d}, c={c:.2f} (p={pm:.4f}): g_ind={gi:+.5f}, g_fg={gf:+.5f}, combo0.3={0.3*gi+0.7*gf:+.5f}", flush=True)
