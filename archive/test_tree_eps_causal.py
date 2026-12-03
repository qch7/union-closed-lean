import math, numpy as np
import torch

def h_bin(q):
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)

print("=== 1. Testing 3-component (w0*d0 + w1*Bern(q)^n + w2*d1) + gate bits under eps-causal (phi(x)=x)! ===")
# Case A: Gate bit A_1 = 1 triggers d1 (prob w2), A_1 = 0 gives (w0/(w0+w1))*d0 + (w1/(w0+w1))*Bern(q)^n (with q >= 0.5)!
# Compute exact eps -> 0^+ derivative per bit (as n -> inf):
# - At step k=1 (u = empty): q_1 = w2. If w2 < 0.5:
#     split prob = w2. A' = d1 (H=0), B' has H = (w1/(w0+w1))*h(q). A'|B' = d1 (H=0).
#     Contribution: -w2 * (w1/(w0+w1)) * h(q).
# - At steps k = 2, 3, ... while prefix is 0^{k-1} (i.e. A_1 = 0 AND A_2 = ... = A_{k-1} = 0):
#     Prob of prefix 0^{k-1} (with k >= 2, m = k-2 zeros in tail):
#       P(0, 0^m) = w0 + w1 * (1-q)^m.
#     Conditional prob q_k(0, 0^m) = w1 * (1-q)^m * q / (w0 + w1*(1-q)^m).
#     If q_k < 0.5:
#       split prob = P(0, 0^m) * q_k = w1 * (1-q)^m * q.
#       A' (bit k=1) is Bern(q) (H = h(q)).
#       B' (bit k=0) is mix of d0 (weight w0 / (w0 + w1*(1-q)^{m+1})) and Bern(q) (weight w1*(1-q)^{m+1} / ...).
#       Under comonotone post-split coupling, A'|B' ~ Bern(q) (H = h(q))!
#       So 2*H(A'|B') - H(A') - H(B') = h(q) - H(B') = (w0 / (w0 + w1*(1-q)^{m+1})) * h(q)!
#       Contribution: + w1 * (1-q)^m * q * (w0 / (w0 + w1*(1-q)^{m+1})) * h(q) !
#   WAIT A SECOND!! Notice that if q >= 0.5, once A hits a 1 in tail, q_j = q >= 0.5 -> NO MORE SPLITS!
#   So the TOTAL derivative per bit (divided by h(q)) is:
#     D = -w2 * w1 / (w0 + w1) + sum_{m=0}^{inf} 1_{q(m) < 0.5} * w1 * (1-q)^m * q * w0 / (w0 + w1*(1-q)^{m+1}) !!

best_p = 1.0
best_cfg = None
for q in np.linspace(0.5001, 0.99, 100):
    for w2 in np.linspace(0.001, 0.49, 100):
        for w1 in np.linspace(0.001, 1.0 - w2 - 1e-4, 100):
            w0 = 1.0 - w1 - w2
            p_marg = max(w2, w2 + w1 * q)
            if p_marg >= best_p:
                continue
            loss1 = w2 * w1 / (w0 + w1)
            gain = 0.0
            r = 1.0
            for m in range(60):
                denom = w0 + w1 * r
                qm = w1 * r * q / denom
                if qm < 0.5:
                    gain += w1 * r * q * w0 / (w0 + w1 * r * (1.0 - q))
                r *= (1.0 - q)
                if r < 1e-12:
                    break
            if gain <= loss1:
                best_p = p_marg
                best_cfg = (w0, w1, w2, q, gain, loss1)

print(f"Case A (1 gate bit + d0 + Bern(q>=0.5)): min p_marg with D <= 0 is p = {best_p:.6f}")
if best_cfg:
    print(f"   cfg: w0={best_cfg[0]:.4f}, w1={best_cfg[1]:.4f}, w2={best_cfg[2]:.4f}, q={best_cfg[3]:.4f}, gain={best_cfg[4]:.5f}, loss={best_cfg[5]:.5f}")

# WAIT A SECOND!! WHAT ABOUT CASE B: K GATE BITS FOR d1, STILL WITH d0 + Bern(q>=0.5)!!
# With K gate bits (each Bern(lam0), total prob of hitting d1 is w2 = 1 - (1-lam0)^K):
#   Total split prob across K gate bits (with phi(x) = x) is STILL sum_{j=0}^{K-1} (1-lam0)^j * lam0 = w2!!
#   Wait: given A_1=0, ..., A_{j-1}=0, at gate bit j:
#     prob of remaining = w0 + w1 + w2_rem.
#     Split prob is P(rem) * q_j = (w0+w1+w2_rem) * (w2_j / (w0+w1+w2_rem)) = w2_j!
#     Loss per split is (w1 / (w0 + w1 + w2_rem_after)) * h(q) <= (w1 / (w0 + w1)) * h(q)!
#   SO K GATE BITS ACTUALLY LOSE *LESS* THAN 1 GATE BIT!!

# WAIT A SECOND!! WHAT ABOUT CASE C: TWO DIFFERENT BERNOULLI COMPONENTS w0*d0 + w1*Bern(q1)^n + w2*Bern(q2)^n (NO GATE BIT!)?!
# AND WHAT IF WE PUT *ZERO* GATE BIT FOR d1, JUST A MIXTURE w0*d0 + w1*Bern(q1)^n + w2*d1?!
# Even better: test an ARBITRARY DEPTH-D BINARY DECISION TREE (with arbitrary branch probs and leaf entropies)!!
# WAIT A SECOND!! STOP EVERYTHING!!
# Think about what our EXACT eps -> 0^+ derivative formula is for ANY distribution mu!
# For ANY prefix tree of depth D where each leaf u has a distribution L_u on the tail (e.g. Bern(q_u)^M or d0 or d1):
# Let's optimize a GENERAL DEPTH-4 TREE (16 leaves, each leaf can be d0, d1, or Bern(q_u)^M) with PyTorch!

print("\n=== 2. Testing GENERAL DEPTH-D PREFIX TREE + Bern(q_leaf)^M tail under EXACT eps -> 0^+ causal coupling (post=comonotone)! ===")
# For a tree of depth D (2^D leaves), at each leaf u in {0..2^D-1}:
#   leaf weight mu_leaf[u] (sum = 1), leaf Bernoulli param q_leaf[u] in [0, 1] (with M -> inf tail bits!).
# Note: tail marginals are p_tail = sum_u mu_leaf[u] * q_leaf[u].
# Prefix bit marginals are p_k = sum_{u: bit_k(u)=1} mu_leaf[u].
# Exact per-tail-bit eps -> 0^+ derivative (M -> inf):
#   1) From splits inside the tail (at leaf u, if q_leaf[u] < 0.5):
#        mu_leaf[u] * q_leaf[u] * log2((1 - q_leaf[u]) / q_leaf[u])
#   2) From splits at internal node v of the depth-D prefix tree (where q_v = P(bit=1 | v) < 0.5):
#        Split probability = P(v) * q_v = P(v1).
#        After splitting into (v1, v0), on the remaining prefix bits of depth D we run comonotone coupling
#        producing a joint distribution P_post(u1, u0) over leaves u1 under v1 and leaves u0 under v0!
#        Then on the M tail bits (M -> inf), for pair of leaves (u1, u0):
#          H_post_tail(u1, u0) = h(max(q_leaf[u1], q_leaf[u0]))  (under comonotone post-split!)
#          (or h(clamp(0.5, max(q1, q2), min(q1+q2, 1))) under max_h post-split!)
#        So contribution of split at node v is:
#          P(v1) * [ 2 * E_{(u1,u0) ~ P_post(v)}[h_post(q[u1], q[u0])] - E_{u1|v1}[h(q[u1])] - E_{u0|v0}[h(q[u0])] ] !

def eval_tree_tail_eps_causal(mu_leaf, q_leaf, D, post_mode="max_h"):
    """
    mu_leaf: (R, 2^D) simplex
    q_leaf: (R, 2^D) in [0, 1]
    Returns:
      deriv: (R,) exact per-tail-bit d/deps [H_lb - H_A]
      H_A: (R,) per-tail-bit H(A) = sum_u mu_leaf[u] * h(q_leaf[u])
      max_p: (R,) max marginal over all D prefix bits and the tail bits!
    """
    R, L = mu_leaf.shape
    qc = torch.clamp(q_leaf, 1e-9, 1.0 - 1e-9)
    h_leaf = -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc)
    H_A = torch.sum(mu_leaf * h_leaf, dim=1)

    # 1) Tail splits (where q_leaf < 0.5):
    tail_gain_leaf = torch.where(
        q_leaf < 0.5,
        qc * torch.log2((1.0 - qc) / qc),
        torch.zeros_like(qc)
    )
    deriv = torch.sum(mu_leaf * tail_gain_leaf, dim=1)

    # Precompute h_post matrix (R, L, L)
    q1 = q_leaf[:, :, None]
    q2 = q_leaf[:, None, :]
    if post_mode == "comonotone":
        zp = torch.maximum(q1, q2)
    elif post_mode == "max_h":
        zp = torch.clamp(torch.full_like(q1 + q2, 0.5), min=torch.maximum(q1, q2), max=torch.clamp(q1 + q2, max=1.0))
    zpc = torch.clamp(zp, 1e-9, 1.0 - 1e-9)
    h_post_mat = -zpc * torch.log2(zpc) - (1.0 - zpc) * torch.log2(1.0 - zpc)

    # Compute conditional leaf probs and prefix marginals
    # For each depth k = 0..D-1 and each node v in 0..2^k-1:
    #   v0 has leaves [v*2^(D-k) .. v*2^(D-k) + 2^(D-k-1) - 1]
    #   v1 has leaves [v*2^(D-k) + 2^(D-k-1) .. (v+1)*2^(D-k) - 1]
    # To simulate comonotone coupling from (v1, v0) down to leaves:
    #   At each remaining depth, couple bit_a ~ Bern(xa) and bit_b ~ Bern(xb) with z = max(xa, xb) (or max_h)!
    # Let's do this cleanly for each k = 0..D-1!
    p_bits = []
    for k in range(D):
        K = 1 << k
        step_sz = L >> (k + 1)
        # Reshape mu_leaf to (R, K, 2, step_sz)
        m_view = mu_leaf.view(R, K, 2, step_sz)
        P_v0 = m_view[:, :, 0, :].sum(dim=2) # (R, K)
        P_v1 = m_view[:, :, 1, :].sum(dim=2) # (R, K)
        P_v = P_v0 + P_v1
        p_bits.append(P_v1.sum(dim=1)) # marginal of prefix bit k!
        denom_v = torch.where(P_v > 1e-15, P_v, torch.ones_like(P_v))
        q_v = P_v1 / denom_v # (R, K)

        # Conditional distributions inside v1 and v0 over their step_sz leaves:
        d1 = torch.where(P_v1 > 1e-15, P_v1, torch.ones_like(P_v1))
        d0 = torch.where(P_v0 > 1e-15, P_v0, torch.ones_like(P_v0))
        dist1 = m_view[:, :, 1, :] / d1[:, :, None] # (R, K, step_sz)
        dist0 = m_view[:, :, 0, :] / d0[:, :, None] # (R, K, step_sz)

        # Compute H(A' | v1) and H(B' | v0)
        h_view = h_leaf.view(R, K, 2, step_sz)
        H1 = torch.sum(dist1 * h_view[:, :, 1, :], dim=2) # (R, K)
        H0 = torch.sum(dist0 * h_view[:, :, 0, :], dim=2) # (R, K)

        # Compute post-split coupling between dist1 and dist0 over remaining (D - k - 1) bits!
        # Start with P_pair of shape (R, K, 1, 1)
        P_pair = torch.ones((R, K, 1, 1), dtype=torch.float64)
        rem = D - k - 1
        for j in range(rem):
            J = 1 << j
            sub = step_sz >> (j + 1)
            d1_j = dist1.view(R, K, J, 2, sub).sum(dim=4) # (R, K, J, 2)
            d0_j = dist0.view(R, K, J, 2, sub).sum(dim=4)
            s1 = d1_j.sum(dim=3)
            s0 = d0_j.sum(dim=3)
            x = d1_j[:, :, :, 1] / torch.where(s1 > 1e-15, s1, torch.ones_like(s1)) # (R, K, J)
            y = d0_j[:, :, :, 1] / torch.where(s0 > 1e-15, s0, torch.ones_like(s0))
            xb = x[:, :, :, None].expand(R, K, J, J)
            yb = y[:, :, None, :].expand(R, K, J, J)
            if post_mode == "comonotone":
                z = torch.maximum(xb, yb)
            elif post_mode == "max_h":
                z = torch.clamp(torch.full_like(xb, 0.5), min=torch.maximum(xb, yb), max=torch.clamp(xb + yb, max=1.0))
            p00 = torch.clamp(1.0 - z, min=0.0)
            p01 = torch.clamp(z - xb, min=0.0)
            p10 = torch.clamp(z - yb, min=0.0)
            p11 = torch.clamp(xb + yb - z, min=0.0)
            Pn = torch.empty((R, K, J, 2, J, 2), dtype=torch.float64)
            Pn[:, :, :, 0, :, 0] = P_pair * p00
            Pn[:, :, :, 0, :, 1] = P_pair * p01
            Pn[:, :, :, 1, :, 0] = P_pair * p10
            Pn[:, :, :, 1, :, 1] = P_pair * p11
            P_pair = Pn.reshape(R, K, 2 * J, 2 * J)

        # P_pair has shape (R, K, step_sz, step_sz)
        # Extract corresponding sub-blocks of h_post_mat!
        # Leaf indices for v1: (2*v + 1)*step_sz + i; for v0: (2*v)*step_sz + j
        hp_v = h_post_mat.view(R, K, 2, step_sz, K, 2, step_sz)
        # Take diagonal in K: index k_idx in 0..K-1, branch 1 vs branch 0
        k_arange = torch.arange(K)
        hp_block = hp_v[:, k_arange, 1, :, k_arange, 0, :] # (R, K, step_sz, step_sz)? Wait: torch advanced indexing puts k_arange FIRST!
        # Let's check shape: hp_v[:, k_arange, 1, :, k_arange, 0, :] has shape (K, R, step_sz, step_sz) -> permute(1,0,2,3)!
        hp_block = hp_block.permute(1, 0, 2, 3) # (R, K, step_sz, step_sz)
        H_post = torch.sum(P_pair * hp_block, dim=(2, 3)) # (R, K)

        # Split happens iff q_v < 0.5, with weight P_v * q_v = P_v1!
        # Wait: use smooth indicator? No, exact hard indicator with straight-through or just exact for now;
        # actually q_v < 0.5 can be non-differentiable at boundary, let's test both exact and check!
        active = (q_v < 0.5).to(torch.float64)
        contrib = active * P_v1 * (2.0 * H_post - H1 - H0)
        deriv = deriv + torch.sum(contrib, dim=1)

    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1) # (R, D+1)
    max_p = torch.max(all_p, dim=1).values
    return deriv, H_A, max_p

for post_mode in ["max_h", "comonotone"]:
    for D in [2, 3, 4]:
        L = 1 << D
        R = 80
        torch.manual_seed(500 + D)
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(1000):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            deriv, H_A, max_p = eval_tree_tail_eps_causal(mu_l, q_l, D, post_mode)
            ngap = deriv / torch.clamp(H_A, min=0.05)
            w_pen = 50.0 if step < 350 else (500.0 if step < 700 else 5000.0)
            pen = w_pen * torch.relu(ngap + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            deriv, H_A, max_p = eval_tree_tail_eps_causal(mu_l, q_l, D, post_mode)
            ngap = deriv / H_A
            valid = (ngap <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  post={post_mode}, D={D}: NO counterexample! min ngap={ngap.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  post={post_mode}, D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, deriv/H={ngap[idx].item():+.5f})", flush=True)
                ml = mu_l[idx].numpy()
                ql = q_l[idx].numpy()
                leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 5e-3]
                print(f"       leaves (path, w, q): {leaves[:8]}", flush=True)
