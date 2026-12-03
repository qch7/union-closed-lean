import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

# ==============================================================================
# TEST 1: ASYMPTOTIC K-BRANCH, R-BLOCK PRODUCT MIXTURES (n -> infinity!)
#   mu = sum_{j=1}^K w_j * prod_{r=1}^R Bern(q_{j, r})^{alpha_r * n}
#   Wait: this generalizes Moffat, Sign-Flip Parity, 2-scale trees, AND K-mixtures!
#   - Marginal on block r: p_r = sum_j w_j * q_{j, r}
#   - Entropy per bit: H(mu)/n = sum_j w_j * sum_r alpha_r * h(q_{j, r})
#   - At theta = 0 (independent A, B):
#       A ~ j (w_j), B ~ l (w_l) independently ->
#       H(Z_0)/n = sum_{j, l} w_j w_l * sum_r alpha_r * h(q_{j,r} + q_{l,r} - q_{j,r}*q_{l,r})
#   - At vector theta = (th_1, ..., th_R) in [0, 1]^R:
#       If we pick S_r ~ Bern(th_r)^{alpha_r n} on each block r:
#       Case (a): Suppose th_r > 0 on enough blocks so A_S uniquely identifies branch j!
#         Then B ALSO comes from branch j, so on block r, Z has marginal:
#         q'_{j,r}(th_r) = th_r * q_{j,r} + (1 - th_r) * (2*q_{j,r} - q_{j,r}^2)!
#         H(Z_th)/n = sum_j w_j * sum_r alpha_r * h(q'_{j,r}(th_r))!
#       Case (b): EVEN MORE GENERAL! What if some branches j1, j2 AGREE on all blocks where th_r > 0?!
#         (E.g. Sign-flip or hierarchical tree where two branches share a prefix!)
#         We can ALSO test a 2-LEVEL TREE where branches (a, b) share block 1 (q_{a, 1}) and differ on block 2 (q_{a, b, 2})!
#         If th_1 > 0, th_2 = 0: A_S identifies 'a' ONLY, so B shares 'a' and resamples 'b' independently!
# ==============================================================================

print("=== TEST 1A: K-BRANCH, R-BLOCK MIXTURE (VECTOR THETA, ALL BRANCHES DISTINGUISHABLE) ===")
for K, R in [(2, 2), (3, 2), (4, 2), (4, 3), (6, 3)]:
    torch.manual_seed(200 + 10*K + R)
    B = 256
    q_raw = (torch.randn((B, K, R), dtype=torch.float64) * 2.0).requires_grad_(True)
    w_raw = (torch.randn((B, K), dtype=torch.float64) * 1.0).requires_grad_(True)
    a_raw = (torch.randn((B, R), dtype=torch.float64) * 1.0).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, w_raw, a_raw], lr=0.05)
    # Test grid of vector thetas:
    # Include (th, th, ..., th) AND single-block perturbations (1, ..., th, ..., 1) AND (0+, ..., th, ..., 0+)!
    th_vecs = []
    for th in [0.001, 0.25, 0.5, 0.75, 0.99]:
        th_vecs.append([th] * R)
    for r in range(R):
        for th in [0.001, 0.5, 0.99]:
            v = [0.999] * R
            v[r] = th
            th_vecs.append(v)
    TH = torch.tensor(th_vecs, dtype=torch.float64) # (T, R)
    best_maxp = 99.0; best_sol = None
    for step in range(500):
        opt.zero_grad()
        q = torch.sigmoid(q_raw) # (B, K, R)
        w = torch.softmax(w_raw, dim=1) # (B, K)
        alpha = torch.softmax(a_raw, dim=1) # (B, R)
        # H_mu: (B,)
        H_mu = (w.unsqueeze(2) * alpha.unsqueeze(1) * h_t(q)).sum(dim=(1, 2))
        # C0: independent
        q1 = q.unsqueeze(2); q2 = q.unsqueeze(1) # (B, K, 1, R), (B, 1, K, R)
        U = q1 + q2 - q1 * q2 # (B, K, K, R)
        ww = w.unsqueeze(2) * w.unsqueeze(1) # (B, K, K)
        H_0 = (ww.unsqueeze(3) * alpha.view(B, 1, 1, R) * h_t(U)).sum(dim=(1, 2, 3))
        v0 = torch.relu(H_0 - H_mu)
        # C_th for each vector theta in TH (T, R):
        qu = 2*q - q*q # (B, K, R)
        # q_th: (B, T, K, R)
        th_v = TH.view(1, -1, 1, R)
        q_th = th_v * q.unsqueeze(1) + (1.0 - th_v) * qu.unsqueeze(1)
        H_th = (w.view(B, 1, K, 1) * alpha.view(B, 1, 1, R) * h_t(q_th)).sum(dim=(2, 3)) # (B, T)
        v_th = torch.relu(H_th - H_mu.unsqueeze(1))
        # max_p across blocks r:
        p_blk = (w.unsqueeze(2) * q).sum(dim=1) # (B, R)
        max_p = p_blk.max(dim=1).values
        pen = 500.0*(v0**2) + 500.0*(v_th**2).sum(dim=1) + 100.0*torch.relu(0.05 - H_mu)**2
        loss = (max_p + pen).sum()
        loss.backward(); opt.step()
        if step % 50 == 0 or step == 499:
            with torch.no_grad():
                mv = torch.maximum(H_0 - H_mu, (H_th - H_mu.unsqueeze(1)).max(dim=1).values)
                valid = (mv <= 1e-5) & (H_mu >= 0.05)
                if valid.any():
                    pv = torch.where(valid, max_p, torch.full_like(max_p, 99.0))
                    bi = int(torch.argmin(pv).item())
                    if pv[bi].item() < best_maxp:
                        best_maxp = pv[bi].item()
                        best_sol = (q[bi].numpy().copy(), w[bi].numpy().copy(), alpha[bi].numpy().copy(), p_blk[bi].numpy().copy())
    print(f"  K={K}, R={R}: MIN max_p = {best_maxp:.6f}")
    if best_sol is not None:
        print(f"    p_blk={np.round(best_sol[3], 4)}, alpha={np.round(best_sol[2], 3)}, w={np.round(best_sol[1], 3)}")

# ==============================================================================
# TEST 1B: WHAT IF WE ALSO ALLOW *NON-DISTINGUISHABLE* TREE BRANCHES (HIERARCHICAL 2-LEVEL)?
#   Block 1 (weight alpha1): depends on outer index a in {0, 1} -> density q1[a]
#   Block 2 (weight alpha2): depends on (a, b) in {0, 1}x{0, 1} -> density q2[a, b]
#   Crucial: If theta = (th1 > 0, th2 = 0): A_S identifies ONLY 'a', NOT 'b'!
#     So on block 1: B has same 'a' (with th1 matching).
#     On block 2: B resamples 'b' INDEPENDENTLY given 'a'!!
#   If theta = (th1 > 0, th2 > 0): A_S identifies BOTH (a, b)!
#   If theta = (0, 0): A and B are completely independent!
#   TEST IF THIS HIERARCHICAL TREE CAN BEAT 0.41936!!
# ==============================================================================
print("\n=== TEST 1B: HIERARCHICAL 2-LEVEL TREE (BLOCK 1 SHARED BY SUB-BRANCHES) ===")
torch.manual_seed(777)
B = 512
q1_raw = (torch.randn((B, 2), dtype=torch.float64) * 2.0).requires_grad_(True)
q2_raw = (torch.randn((B, 2, 2), dtype=torch.float64) * 2.0).requires_grad_(True)
wa_raw = (torch.randn((B, 2), dtype=torch.float64) * 1.0).requires_grad_(True)
wb_raw = (torch.randn((B, 2, 2), dtype=torch.float64) * 1.0).requires_grad_(True)
al_raw = (torch.randn((B, 2), dtype=torch.float64) * 1.0).requires_grad_(True)
opt = torch.optim.Adam([q1_raw, q2_raw, wa_raw, wb_raw, al_raw], lr=0.05)
best_tree = 99.0; best_tsol = None
for step in range(600):
    opt.zero_grad()
    q1 = torch.sigmoid(q1_raw) # (B, 2)
    q2 = torch.sigmoid(q2_raw) # (B, 2, 2)
    wa = torch.softmax(wa_raw, dim=1) # (B, 2)
    wb = torch.softmax(wb_raw, dim=2) # (B, 2, 2) conditional prob of b given a
    w = wa.unsqueeze(2) * wb # (B, 2, 2)
    al = torch.softmax(al_raw, dim=1) # (B, 2)
    al1, al2 = al[:, 0], al[:, 1]
    H_mu = al1 * (wa * h_t(q1)).sum(dim=1) + al2 * (w * h_t(q2)).sum(dim=(1, 2))
    # 1. theta = (0, 0): full independent
    q1u = q1.unsqueeze(2) + q1.unsqueeze(1) - q1.unsqueeze(2)*q1.unsqueeze(1) # (B,2,2)
    H0_1 = (wa.unsqueeze(2)*wa.unsqueeze(1)*h_t(q1u)).sum(dim=(1,2))
    wf = w.view(B, 4); q2f = q2.view(B, 4)
    q2u = q2f.unsqueeze(2) + q2f.unsqueeze(1) - q2f.unsqueeze(2)*q2f.unsqueeze(1)
    H0_2 = (wf.unsqueeze(2)*wf.unsqueeze(1)*h_t(q2u)).sum(dim=(1,2))
    H_00 = al1 * H0_1 + al2 * H0_2
    # 2. theta = (th1, 0) for th1 in {0.01, 0.5, 0.99}: identifies 'a', resamples 'b' indep given 'a'!
    v_all = [torch.relu(H_00 - H_mu)]
    for th1 in [0.01, 0.5, 0.99]:
        q1_th = th1*q1 + (1-th1)*(2*q1 - q1*q1)
        H1 = (wa * h_t(q1_th)).sum(dim=1)
        # block 2: same a, indep b1, b2 ~ wb[a]
        q2a = q2.unsqueeze(3) + q2.unsqueeze(2) - q2.unsqueeze(3)*q2.unsqueeze(2) # (B,2,2,2)
        wba = wb.unsqueeze(3) * wb.unsqueeze(2) # (B,2,2,2)
        H2 = (wa * (wba * h_t(q2a)).sum(dim=(2,3))).sum(dim=1)
        v_all.append(torch.relu(al1*H1 + al2*H2 - H_mu))
    # 3. theta = (th1, th2) > 0: identifies (a, b)
    for th1, th2 in [(0.5, 0.5), (0.99, 0.5), (0.5, 0.99), (0.99, 0.99), (0.01, 0.01)]:
        q1_th = th1*q1 + (1-th1)*(2*q1 - q1*q1)
        q2_th = th2*q2 + (1-th2)*(2*q2 - q2*q2)
        H_t = al1*(wa*h_t(q1_th)).sum(dim=1) + al2*(w*h_t(q2_th)).sum(dim=(1,2))
        v_all.append(torch.relu(H_t - H_mu))
    v_stack = torch.stack(v_all, dim=1)
    p1 = (wa * q1).sum(dim=1)
    p2 = (w * q2).sum(dim=(1, 2))
    max_p = torch.maximum(p1, p2)
    pen = 500.0*(v_stack**2).sum(dim=1) + 100.0*torch.relu(0.05 - H_mu)**2
    loss = (max_p + pen).sum()
    loss.backward(); opt.step()
    if step % 50 == 0 or step == 599:
        with torch.no_grad():
            mv = v_stack.max(dim=1).values
            valid = (mv <= 1e-5) & (H_mu >= 0.05)
            if valid.any():
                pv = torch.where(valid, max_p, torch.full_like(max_p, 99.0))
                bi = int(torch.argmin(pv).item())
                if pv[bi].item() < best_tree:
                    best_tree = pv[bi].item()
                    best_tsol = (p1[bi].item(), p2[bi].item(), al[bi].numpy().copy(), q1[bi].numpy().copy(), q2[bi].numpy().copy(), w[bi].numpy().copy())
print(f"  2-Level Tree: MIN max_p = {best_tree:.6f}")
if best_tsol:
    print(f"    p1={best_tsol[0]:.5f}, p2={best_tsol[1]:.5f}, alpha={np.round(best_tsol[2], 3)}")
    print(f"    q1={np.round(best_tsol[3], 4)}, q2={np.round(best_tsol[4], 4)}, w={np.round(best_tsol[5], 4)}")
