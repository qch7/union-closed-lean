import math
import itertools
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def exact_bellman_V1(mu, n):
    B = mu.shape[0]
    N = 1 << n
    qs = []
    for k in range(n):
        K = 1 << k; rem = N // (2 * K)
        m_k1 = mu.view(B, 2 * K, rem).sum(dim=2).view(B, K, 2)
        m_k = m_k1.sum(dim=2)
        q = m_k1[:, :, 1] / torch.where(m_k > 1e-15, m_k, torch.ones_like(m_k))
        qs.append(q)
    V = torch.zeros((B, N, N), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        V4 = V.view(B, K, 2, K, 2)
        v00 = V4[:, :, 0, :, 0]; v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]; v11 = V4[:, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10
        q = qs[k]
        x = q[:, :, None].expand(B, K, K)
        y = q[:, None, :].expand(B, K, K)
        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        t_unc = torch.sigmoid(dV * math.log(2.0))
        t = torch.minimum(torch.maximum(t_unc, t_lo), t_hi)
        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)
        V = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
            + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11
    return V[:, 0, 0]

def permute_mu(mu, n, perm):
    # perm[k] = which original bit goes to new position k (0-indexed from MSB)
    B = mu.shape[0]
    N = 1 << n
    # reshape mu to (B, 2, 2, ..., 2)
    t = mu.view([B] + [2]*n)
    t = t.permute([0] + [1 + p for p in perm]).contiguous()
    return t.view(B, N)

# 1. Check the n=4 extremizer (max_p = 0.4863) under ALL 24 permutations!
print("=== TEST 1: Does reversing/permuting bits kill the n=4 extremizer (0.4863)? ===", flush=True)
mu4 = torch.zeros((1, 16), dtype=torch.float64)
d4 = {'0001': 0.1361, '0010': 0.1364, '0100': 0.0689, '0101': 0.0694, '0111': 0.1024,
      '1000': 0.1170, '1010': 0.1243, '1101': 0.1222, '1110': 0.1227}
for s, v in d4.items():
    mu4[0, int(s, 2)] = v
mu4 = mu4 / mu4.sum()
H4 = float(-torch.sum(mu4 * torch.log2(torch.clamp(mu4, min=1e-15))))
vals = []
for perm in itertools.permutations(range(4)):
    mp = permute_mu(mu4, 4, perm)
    v = float(exact_bellman_V1(mp, 4).item())
    vals.append((v - H4, perm))
vals.sort()
print(f"  H4 = {H4:.6f}")
print(f"  min (V1^pi - H4) = {vals[0][0]:+.6f} at perm={vals[0][1]}")
print(f"  rev (3,2,1,0)    = {float(exact_bellman_V1(permute_mu(mu4,4,(3,2,1,0)),4).item()) - H4:+.6f}")
print(f"  max (V1^pi - H4) = {vals[-1][0]:+.6f} at perm={vals[-1][1]}")
print(f"  mean(V1^pi - H4) = {np.mean([x[0] for x in vals]):+.6f}")

# 2. Check ALL 120 permutations on the n=5 extremizer (0.4922)!
print("\n=== TEST 2: Permutations on the n=5 extremizer (0.4922) ===", flush=True)
mu5 = torch.zeros((1, 32), dtype=torch.float64)
d5 = {'00010': 0.2033, '00100': 0.0499, '00110': 0.0521, '01100': 0.2047,
      '10000': 0.0194, '10111': 0.1853, '11000': 0.2849}
for s, v in d5.items():
    mu5[0, int(s, 2)] = v
mu5 = mu5 / mu5.sum()
H5 = float(-torch.sum(mu5 * torch.log2(torch.clamp(mu5, min=1e-15))))
v_rev5 = float(exact_bellman_V1(permute_mu(mu5, 5, (4,3,2,1,0)), 5).item())
v_all5 = [float(exact_bellman_V1(permute_mu(mu5, 5, p), 5).item()) - H5 for p in itertools.permutations(range(5))]
print(f"  H5 = {H5:.6f}, fwd={v_all5[0]:+.6f}, rev={v_rev5-H5:+.6f}, max={max(v_all5):+.6f}, mean={np.mean(v_all5):+.6f}")

# 3. CRITICAL TEST: Can we push FIXED-ORDER V1(mu) == H(mu) WAY BELOW 0.486 using
#    a K-component mixture of m=2 or m=3 blocks repeated M -> inf times?!
#    Wait: in the M -> inf limit, a prefix tree of depth d with leaves nu_1, ..., nu_K (each m-bit with V(nu_j,nu_j)==H(nu_j))
#    has V1 == H0 IF AND ONLY IF at every prefix split (L, R), either Delta(L, R) > 0 (any q in (0,1)),
#    or Delta(L, R) == 0 (q >= 1/2)!
#    Even simpler: test a 2-level prefix (K = 4 leaves: nu_00, nu_01, nu_10, nu_11) of m = 2 bit blocks!
print("\n=== TEST 3: Can a 4-leaf M->inf mixture of 2-bit blocks push fixed-order V1==H0 below 0.48? ===", flush=True)
# Parameterize 4 leaves nu_00, nu_01, nu_10, nu_11 on the exact 2-bit V==H manifold,
# AND optimize prefix probs (q_root, q_0, q_1) so that Delta_0 > 0, Delta_1 > 0, Delta_root > 0!
# Wait: at M -> inf, V(branch 0, branch 1) is the Bellman value on the 2-bit prefix with leaf payoffs V(nu_a, nu_b)!
# Even better: just put M = 1 copy of 2-bit block after 2-bit prefix = n = 4, OR compute M -> inf directly!
def eval_4leaf_minf(mu_leaves, q_root, q0, q1):
    # mu_leaves: (B, 4, 4) -- 4 leaves, each a 2-bit dist with V==H!
    B = mu_leaves.shape[0]
    # Compute H_leaf (B, 4) and pairwise V_leaf (B, 4, 4)
    H_l = -torch.sum(mu_leaves * torch.log2(torch.clamp(mu_leaves, min=1e-15)), dim=2) # (B, 4)
    # Pairwise V(a, b) for 2-bit dists:
    # q1(a) = a[2] + a[3]; q2(a|0) = a[1]/(a[0]+a[1]); q2(a|1) = a[3]/(a[2]+a[3])
    p1 = mu_leaves[:, :, 2] + mu_leaves[:, :, 3] # (B, 4)
    d0 = mu_leaves[:, :, 0] + mu_leaves[:, :, 1]
    d1 = mu_leaves[:, :, 2] + mu_leaves[:, :, 3]
    q20 = mu_leaves[:, :, 1] / torch.where(d0 > 1e-12, d0, torch.ones_like(d0))
    q21 = mu_leaves[:, :, 3] / torch.where(d1 > 1e-12, d1, torch.ones_like(d1))

    def gstar(x, y):
        u_lo = torch.maximum(x, y)
        u_hi = torch.clamp(x + y, max=1.0)
        # max of h(u) on [u_lo, u_hi]
        u_opt = torch.clamp(torch.full_like(u_lo, 0.5), min=0.0)
        u_opt = torch.minimum(torch.maximum(u_opt, u_lo), u_hi)
        return h_t(u_opt)

    # All pairs (i, j) in 4 x 4
    # v00[b, i, j] = gstar(q20[b,i], q20[b,j])
    v00 = gstar(q20[:, :, None], q20[:, None, :])
    v01 = gstar(q20[:, :, None], q21[:, None, :])
    v10 = gstar(q21[:, :, None], q20[:, None, :])
    v11 = gstar(q21[:, :, None], q21[:, None, :])
    dV = v00 + v11 - v01 - v10
    x = p1[:, :, None].expand(B, 4, 4)
    y = p1[:, None, :].expand(B, 4, 4)
    t_lo = torch.clamp(1.0 - x - y, min=0.0)
    t_hi = 1.0 - torch.maximum(x, y)
    t = torch.minimum(torch.maximum(torch.sigmoid(dV * math.log(2.0)), t_lo), t_hi)
    V_leaf = h_t(1.0 - t) + t*v00 + torch.clamp(1-x-t,min=0)*v01 + torch.clamp(1-y-t,min=0)*v10 + torch.clamp(t+x+y-1,min=0)*v11

    # Now on the M -> inf limit of depth-2 prefix (q_root, q0, q1):
    # Branch 0 has leaves (0, 1) with prob (1-q0, q0):
    #   H(B0) = (1-q0)*H_l[:,0] + q0*H_l[:,1]
    #   Delta0 = H_l[:,0] + H_l[:,1] - 2*V_leaf[:,0,1]  (need Delta0 >= 0 if q0 < 0.5!)
    # Branch 1 has leaves (2, 3) with prob (1-q1, q1):
    #   H(B1) = (1-q1)*H_l[:,2] + q1*H_l[:,3]
    #   Delta1 = H_l[:,2] + H_l[:,3] - 2*V_leaf[:,2,3]  (need Delta1 >= 0 if q1 < 0.5!)
    # Cross V(B0, B1) = max_{t in [max(0,1-q0-q1), 1-max(q0,q1)]} (t*V02 + (1-q0-t)*V03 + (1-q1-t)*V12 + (t+q0+q1-1)*V13)
    #   (linear in t, so max is at endpoints t_lo or t_hi!)
    t_lo_r = torch.clamp(1.0 - q0 - q1, min=0.0)
    t_hi_r = 1.0 - torch.maximum(q0, q1)
    def eval_cross(tt):
        return tt*V_leaf[:,0,2] + torch.clamp(1-q0-tt,min=0)*V_leaf[:,0,3] + torch.clamp(1-q1-tt,min=0)*V_leaf[:,1,2] + torch.clamp(tt+q0+q1-1,min=0)*V_leaf[:,1,3]
    V_B01 = torch.maximum(eval_cross(t_lo_r), eval_cross(t_hi_r))
    H_B0 = (1 - q0)*H_l[:,0] + q0*H_l[:,1]
    H_B1 = (1 - q1)*H_l[:,2] + q1*H_l[:,3]
    Delta_root = H_B0 + H_B1 - 2.0 * V_B01

    Delta0 = H_l[:,0] + H_l[:,1] - 2.0 * V_leaf[:,0,1]
    Delta1 = H_l[:,2] + H_l[:,3] - 2.0 * V_leaf[:,2,3]

    # Marginals of the 2-bit blocks (and prefix bits q_root, (1-q_root)q0 + q_root*q1):
    w = torch.stack([(1-q_root)*(1-q0), (1-q_root)*q0, q_root*(1-q1), q_root*q1], dim=1) # (B, 4)
    p_b1 = torch.sum(w * p1, dim=1)
    p_b2 = torch.sum(w * (mu_leaves[:, :, 1] + mu_leaves[:, :, 3]), dim=1)
    p_p1 = q_root
    p_p2 = (1 - q_root)*q0 + q_root*q1
    max_p = torch.maximum(torch.maximum(p_b1, p_b2), torch.maximum(p_p1, p_p2))
    return max_p, Delta0, Delta1, Delta_root, torch.stack([p_p1, p_p2, p_b1, p_b2], dim=1)

# Parameterize each of the 4 leaves on the 2-bit V==H manifold!
B = 400
torch.manual_seed(2026)
# For each 2-bit leaf: zero_masks for q20, q21, q1
zm20 = torch.rand((B, 4)) < 0.35
zm21 = torch.rand((B, 4)) < 0.35
zm1  = torch.rand((B, 4)) < 0.15
a20 = torch.randn((B, 4), dtype=torch.float64, requires_grad=True)
a21 = torch.randn((B, 4), dtype=torch.float64, requires_grad=True)
a1  = torch.randn((B, 4), dtype=torch.float64, requires_grad=True)
ar  = torch.randn(B, dtype=torch.float64, requires_grad=True)
aq0 = torch.randn(B, dtype=torch.float64, requires_grad=True)
aq1 = torch.randn(B, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([a20, a21, a1, ar, aq0, aq1], lr=0.08)

for step in range(400):
    opt.zero_grad()
    q20 = torch.where(zm20, torch.zeros_like(a20), 0.5 + 0.5*torch.sigmoid(a20))
    q21 = torch.where(zm21, torch.zeros_like(a21), 0.5 + 0.5*torch.sigmoid(a21))
    H20 = torch.where(zm20, torch.zeros_like(q20), h_t(q20))
    H21 = torch.where(zm21, torch.zeros_like(q21), h_t(q21))
    u_lo = torch.maximum(q20, q21); u_hi = torch.clamp(q20 + q21, max=1.0)
    V201 = h_t(torch.minimum(torch.maximum(torch.full_like(u_lo, 0.5), u_lo), u_hi))
    q1_min = torch.sigmoid(-(H20 + H21 - 2*V201) * math.log(2.0))
    q1 = torch.where(zm1, torch.zeros_like(a1), q1_min + (1 - q1_min)*torch.sigmoid(a1))
    mu_l = torch.stack([(1-q1)*(1-q20), (1-q1)*q20, q1*(1-q21), q1*q21], dim=2) # (B, 4, 4)

    q_root = torch.sigmoid(ar); q0 = torch.sigmoid(aq0); q1p = torch.sigmoid(aq1)
    max_p, D0, D1, Dr, pvec = eval_4leaf_minf(mu_l, q_root, q0, q1p)
    # Constraints: if q0 < 0.5 need D0 >= 0; if q1p < 0.5 need D1 >= 0; if q_root < 0.5 need Dr >= 0
    # Simply enforce D0 >= 0, D1 >= 0, Dr >= 0 (or q >= 0.5) via soft min!
    v0 = torch.minimum(torch.relu(-D0 + 1e-4), torch.relu(0.5 - q0))
    v1 = torch.minimum(torch.relu(-D1 + 1e-4), torch.relu(0.5 - q1p))
    vr = torch.minimum(torch.relu(-Dr + 1e-4), torch.relu(0.5 - q_root))
    w_pen = 50.0 if step < 150 else 2000.0
    loss = torch.sum(max_p + w_pen * (v0**2 + v1**2 + vr**2))
    loss.backward()
    opt.step()

with torch.no_grad():
    q20 = torch.where(zm20, torch.zeros_like(a20), 0.5 + 0.5*torch.sigmoid(a20))
    q21 = torch.where(zm21, torch.zeros_like(a21), 0.5 + 0.5*torch.sigmoid(a21))
    H20 = torch.where(zm20, torch.zeros_like(q20), h_t(q20))
    H21 = torch.where(zm21, torch.zeros_like(q21), h_t(q21))
    u_lo = torch.maximum(q20, q21); u_hi = torch.clamp(q20 + q21, max=1.0)
    V201 = h_t(torch.minimum(torch.maximum(torch.full_like(u_lo, 0.5), u_lo), u_hi))
    q1_min = torch.sigmoid(-(H20 + H21 - 2*V201) * math.log(2.0))
    q1 = torch.where(zm1, torch.zeros_like(a1), q1_min + (1 - q1_min)*torch.sigmoid(a1))
    mu_l = torch.stack([(1-q1)*(1-q20), (1-q1)*q20, q1*(1-q21), q1*q21], dim=2)
    q_root = torch.sigmoid(ar); q0 = torch.sigmoid(aq0); q1p = torch.sigmoid(aq1)
    max_p, D0, D1, Dr, pvec = eval_4leaf_minf(mu_l, q_root, q0, q1p)
    ok = ((D0 >= -1e-4) | (q0 >= 0.4999)) & ((D1 >= -1e-4) | (q1p >= 0.4999)) & ((Dr >= -1e-4) | (q_root >= 0.4999))
    idxs = torch.where(ok)[0]
    bi = idxs[torch.argmin(max_p[idxs])].item()
    print(f"  4-leaf M->inf (2-bit blocks): MIN max_p = {max_p[bi].item():.6f}, pvec={np.round(pvec[bi].numpy(), 4)}")
    print(f"    q_root={q_root[bi].item():.4f}, q0={q0[bi].item():.4f}, q1={q1p[bi].item():.4f}")
    print(f"    D0={D0[bi].item():+.4f}, D1={D1[bi].item():+.4f}, Dr={Dr[bi].item():+.4f}")
    for j in range(4):
        print(f"    leaf {j}: {np.round(mu_l[bi, j].numpy(), 4)}")
