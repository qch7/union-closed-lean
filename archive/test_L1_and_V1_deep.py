import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# 1. Test (L1) = replacing V_{k+1}(s0, s1) by H_lb^ind(mu_{s0}, mu_{s1}) at EVERY node (k, s)!
#    Notice: (L1) is STRICTLY WEAKER than V1(mu) == H(mu), AND uses ONLY independent cross-branch coupling!
#    Wait: what is the minimum max_p of a distribution mu satisfying (L1) at every node (k, s)?
def eval_L1_manifold(alpha_list, zero_mask_list, n):
    """
    Constructs a batch of B distributions guaranteed to satisfy (L1):
      H_{k+1}(s0) + H_{k+1}(s1) - 2 H_lb^ind(mu_{s0}, mu_{s1}) >= log2((1 - q_k(s))/q_k(s))
    at EVERY node (k, s) with q_k(s) > 0!
    """
    B = alpha_list[0].shape[0]
    N = 1 << n
    H_next = torch.zeros((B, N), dtype=torch.float64)
    I_next = torch.zeros((B, N, N), dtype=torch.float64) # I_k(s1, s2) = H_lb^ind(mu_{s1}, mu_{s2})
    q_list = [None] * n

    for k in range(n - 1, -1, -1):
        K = 1 << k
        H0_c = H_next[:, 0::2]; H1_c = H_next[:, 1::2]
        idx_s = torch.arange(K, dtype=torch.long)
        I01_c = I_next[:, 2*idx_s, 2*idx_s+1]
        rhs = H0_c + H1_c - 2.0 * I01_c
        q_min = torch.sigmoid(-rhs * math.log(2.0))
        q_pos = q_min + (1.0 - q_min) * torch.sigmoid(alpha_list[k])
        zm = zero_mask_list[k]
        qk = torch.where(zm, torch.zeros_like(q_pos), q_pos)
        q_list[k] = qk

        hk_bit = torch.where(zm | (qk > 1.0 - 1e-12), torch.zeros_like(qk), h_t(qk))
        Hk = hk_bit + (1.0 - qk) * H0_c + qk * H1_c

        # Independent coupling recursion for I_k(s1, s2):
        I4 = I_next.view(B, K, 2, K, 2)
        i00 = I4[:, :, 0, :, 0]; i01 = I4[:, :, 0, :, 1]
        i10 = I4[:, :, 1, :, 0]; i11 = I4[:, :, 1, :, 1]
        x = qk[:, :, None].expand(B, K, K)
        y = qk[:, None, :].expand(B, K, K)
        u = x + y - x * y
        Ik = torch.where((u < 1e-12) | (u > 1.0 - 1e-12), torch.zeros_like(u), h_t(u)) \
             + (1-x)*(1-y)*i00 + (1-x)*y*i01 + x*(1-y)*i10 + x*y*i11

        H_next = Hk
        I_next = Ik

    mu = torch.ones((B, 1), dtype=torch.float64)
    for k in range(n):
        qk = q_list[k]
        mu = torch.stack([mu*(1-qk), mu*qk], dim=2).reshape(B, 2*mu.shape[1])
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    p_vec = torch.matmul(mu, bmat)
    max_p = torch.max(p_vec, dim=1).values
    return max_p, p_vec, H_next[:, 0], mu

print("=== TEST 1: Threshold of LOCAL (L1) [independent cross-branch] for n=2, 3, 4, 5 ===", flush=True)
for n, B, steps in [(2, 200, 250), (3, 300, 300), (4, 300, 300), (5, 160, 250)]:
    torch.manual_seed(300 + n)
    p_zeros = torch.linspace(0.0, 0.7, B)
    zms = []
    for k in range(n):
        frac = p_zeros * ((k + 1) / n) ** 1.2
        zm = torch.rand((B, 1 << k)) < frac[:, None]
        if k == 0: zm[:, 0] = False
        zms.append(zm)
    alphas = [torch.randn((B, 1 << k), dtype=torch.float64) * 2.0 - 2.0 for k in range(n)]
    for a in alphas: a.requires_grad_(True)
    opt = torch.optim.Adam(alphas, lr=0.1)
    for step in range(steps):
        opt.zero_grad()
        max_p, p_vec, H0, mu = eval_L1_manifold(alphas, zms, n)
        loss = torch.sum(max_p + 10.0 * torch.relu(0.05 - H0)**2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        max_p, p_vec, H0, mu = eval_L1_manifold(alphas, zms, n)
        ok = H0 >= 0.01
        idxs = torch.where(ok)[0]
        bi = idxs[torch.argmin(max_p[idxs])].item()
        mv = mu[bi].numpy()
        supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(1 << n) if mv[u] > 5e-3]
        print(f"  (L1) n={n}: MIN max_p = {max_p[bi].item():.6f} (H0={H0[bi].item():.4f}), p_vec={np.round(p_vec[bi].numpy(), 4)}", flush=True)
        if n <= 4:
            print(f"       supp={supp[:10]}", flush=True)

# 2. WAIT A SECOND! Test (L1) on M -> inf 1-bit prefix + Bern(q)^M!
#    Wait: on Bern(q)^M, q_n = q, so (L1) ALREADY requires q >= 0.5!!
#    What about (L1) on a 2-component M -> inf mixture of Bern(q0)^M and Bern(q1)^M with q0, q1 in {0} u [0.5, 1]?!
#    On Bern(q0)^M and Bern(q1)^M:
#      H0 = M h(q0), H1 = M h(q1), I01 = M h(q0 + q1 - q0 q1)!
#      Check H0 + H1 - 2 I01 >= 0!
#      Take q0 = 0.5, q1 = 0.5: h(0.5) + h(0.5) - 2 h(0.75) = 2 - 2*0.8113 = +0.3774 > 0!!
#      OH!! WAIT A SECOND!! CHECK THAT!!
#      IF q0 = 0.5 and q1 = 0.5, H(Bern(0.5)) + H(Bern(0.5)) - 2 H(Bern(0.75)) = +0.3774 > 0!
#      Wait: that still has p = 0.5!
#      WHAT IF q0 = 0.5 and q1 = 0?!
#      h(0.5) + 0 - 2 h(0.5) = -1 < 0 (FAILS!)
#      WHAT IF q0 = 0.5 and q1 = 0.6? Then p > 0.5!
#      HOLD ON! What about TWO blocks:
#        Leaf 0: Bern(0.5)^M x Bern(0.5)^M (marginals 0.5, 0.5) -> STILL 0.5!
#        To get < 0.5 on block 1, ONE leaf must have q = 0 on block 1!!
#        Check: Leaf 0 = (Bern(0.5), 0) [H = 1] and Leaf 1 = (0, Bern(0.5)) [H = 1]?
#        Then I01 = h(0.5) + h(0.5) = 2 -> Delta = 1 + 1 - 4 = -2 < 0!
#        WAIT: What about Leaf 0 = (Bern(0.5)^a, Bern(0.5)^b, 0^c) and Leaf 1 = (Bern(0.5)^a, 0^b, Bern(0.5)^c)!!
#        STOP EVERYTHING!! COMPUTE THAT RIGHT NOW!!
#        On the 'a' shared Bern(0.5) blocks:
#          H0 + H1 - 2 I01 = a * (2 - 2*h(0.75)) = +0.3774 * a!!
#        On the 'b' and 'c' unshared (0.5, 0) blocks:
#          H0 + H1 - 2 I01 = -(b + c) * 1.0!!
#        SO Delta >= 0  <==>  0.3774 * a >= b + c!!
#        IF b = c = 0.1887 * a, THEN:
#          - Block 'a' has marginal 0.5000! (Wait: STILL 0.5000 on block 'a'!!)
#        TO MAKE BLOCK 'a' < 0.5000, YOU NEED A THIRD LEAF THAT HAS 0 ON BLOCK 'a'!!
print("\n=== TEST 2: Can a K-leaf mixture of Bern(q_{j,r}) (q in {0} u [0.5,1]) beat 0.5 under (L1)? ===", flush=True)
# Check K=3 components with cyclic symmetry:
#   Comp 1: (0.5, 0.5, 0)
#   Comp 2: (0.5, 0, 0.5)
#   Comp 3: (0, 0.5, 0.5)
#   Marginals of each block = 2/3 * 0.5 = 1/3 = 0.3333!!
#   WAIT A SECOND!! CHECK Delta BETWEEN COMP 1 AND COMP 2:
#     Block 1: (0.5, 0.5) -> +0.3774
#     Block 2: (0.5, 0)   -> -1.0
#     Block 3: (0, 0.5)   -> -1.0
#     Total Delta = 0.3774 - 2 = -1.6226 < 0!
#   WHAT ABOUT K COMPONENTS WHERE EACH COMPONENT HAS (1-eps) FRACTION OF BLOCKS AT 0.5 AND eps AT 0?!
#     Wait: between ANY two components, (1 - 2*eps) blocks are (0.5, 0.5) [+0.3774], and 2*eps blocks are (0.5, 0) [-1.0]!
#     Delta = (1 - 2*eps)*0.3774 - 2*eps >= 0  <==>  2*eps * 1.3774 <= 0.3774  <==>  eps <= 0.1370!!
#     OH!! MY!! GOD!! COMPUTE THE MARGINAL OF EVERY BLOCK AT eps = 0.1370!!
#     p = (1 - eps) * 0.5 = 0.8630 * 0.5 = 0.4315!!
#     WAIT A SECOND!! DOES THAT WORK FOR (L1) — AND DOES IT WORK FOR FULL BELLMAN V1?!
#     CHECK FULL BELLMAN V1 ON (0.5, 0.5)!!
#     For FULL BELLMAN V1, g*(0.5, 0.5) = h(0.5) = 1.0000, so Delta(0.5, 0.5) = 1 + 1 - 2*1 = 0.0000 (NOT +0.3774)!!
#     SO FULL BELLMAN V1 COMPLETELY KILLS THAT (L1) COUNTEREXAMPLE!!
eps = 0.37744375 / (2 * (1 + 0.37744375))
print(f"  ANALYTIC KILLER FOR (L1): K-component Bern(0.5)/0 symmetric blocks:")
print(f"    eps_max = {eps:.6f} ==> max_p for (L1) drops to (1-eps)*0.5 = {(1-eps)*0.5:.6f}!!")
print(f"    AND what if we use Bern(q) with q > 0.5 instead of 0.5? Check optimal q in [0.5, 1]:")
best_p_L1 = 1.0; best_q = 0.5
for q in np.linspace(0.5, 0.999, 500):
    hq = -(q*math.log2(q) + (1-q)*math.log2(1-q))
    u = 2*q - q*q
    hu = -(u*math.log2(u) + (1-u)*math.log2(1-u))
    # (q, q) gives 2*hq - 2*hu; (q, 0) gives -hq!
    # Wait: if fraction alpha of components have 0 and (1-alpha) have q:
    # between two random components: prob (1-alpha)^2 of (q,q) and 2*alpha*(1-alpha) of (q,0)
    # For a binary split with exact balanced subsets of K components, two distinct components share (1-2*alpha) at (q,q) and 2*alpha at (q,0)
    # Wait: maximize alpha s.t. (1 - 2*alpha)*(2*hq - 2*hu) - 2*alpha*hq >= 0
    # Wait: even simpler! Check average pair: (1-alpha)^2 * (2*hq - 2*hu) >= 2*alpha*(1-alpha)*hq
    #   <==> (1-alpha)*(hq - hu) >= alpha*hq  <==>  alpha <= (hq - hu) / (2*hq - hu)!
    a_max = (hq - hu) / (2*hq - hu)
    p_val = (1 - a_max) * q
    if p_val < best_p_L1:
        best_p_L1 = p_val; best_q = q
print(f"    Optimal (L1) Bern(q)/0 mixture: q = {best_q:.4f}, p = {best_p_L1:.6f}!! (Note: 1/3 at q->1? Check!)")
