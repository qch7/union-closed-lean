import math, numpy as np, torch

torch.set_num_threads(4)

def eval_C_H_single(p0, p1, m):
    N = 1 << m
    C = np.zeros((N, N), dtype=np.float64)
    H0 = -float(np.sum(p0[p0 > 0] * np.log2(p0[p0 > 0])))
    H1 = -float(np.sum(p1[p1 > 0] * np.log2(p1[p1 > 0])))
    m0 = [None] * (m + 1); m1 = [None] * (m + 1)
    m0[m] = p0; m1[m] = p1
    for k in range(m - 1, -1, -1):
        m0[k] = m0[k + 1].reshape(1 << k, 2).sum(axis=1)
        m1[k] = m1[k + 1].reshape(1 << k, 2).sum(axis=1)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        q0 = np.where(m0[k] > 1e-15, m0[k + 1].reshape(K, 2)[:, 1] / np.where(m0[k] > 1e-15, m0[k], 1.0), 0.0)
        q1 = np.where(m1[k] > 1e-15, m1[k + 1].reshape(K, 2)[:, 1] / np.where(m1[k] > 1e-15, m1[k], 1.0), 0.0)
        x = q0[:, None]; y = q1[None, :]
        mx = np.maximum(x, y); mn = np.minimum(x, y)
        hb = np.where((mx < 1e-12) | (mx > 1.0 - 1e-12), 0.0,
                      -np.clip(mx, 1e-12, 1-1e-12)*np.log2(np.clip(mx, 1e-12, 1-1e-12))
                      -np.clip(1-mx, 1e-12, 1-1e-12)*np.log2(np.clip(1-mx, 1e-12, 1-1e-12)))
        C4 = C.reshape(K, 2, K, 2)
        C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(y-x,0.0)*C4[:,0,:,1] + np.maximum(x-y,0.0)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return float(C[0, 0]), H0, H1

def is_uc(mask, N):
    elems = [u for u in range(N) if (mask >> u) & 1]
    for a in elems:
        for b in elems:
            if not ((mask >> (a | b)) & 1): return False
    return True

# 1. EXHAUSTIVE 3-bit UC pairs with C(A, B) <= (H(A) + H(B))/2 (and general q-weighted: C(A,B) <= (1-q)H(A) + q H(B)? Wait: for nu0 = A^{k1} x B^{k2}, nu1 = B^{k1} x A^{k2}, C(nu0, nu1) = (k1+k2)C(A,B) <= k1 H(A)+k2 H(B) AND <= k2 H(A)+k1 H(B) ==> min is (H(A)+H(B))/2 at k1=k2!)
print("=== 1. EXHAUSTIVE 3-bit UC pairs with C(A, B) <= (H(A) + H(B))/2 ===", flush=True)
uc3 = [m for m in range(1, 256) if is_uc(m, 8) and bin(m).count('1') >= 2]
bmat3 = np.array([[(u >> (2 - k)) & 1 for k in range(3)] for u in range(8)], dtype=np.float64)
dist3 = {}; pvec3 = {}
for m in uc3:
    elems = [u for u in range(8) if (m >> u) & 1]
    v = np.zeros(8); v[elems] = 1.0 / len(elems)
    dist3[m] = v; pvec3[m] = v @ bmat3

best_avg = 9.0; w_avg = None
best_strict = 9.0; w_st = None
for i, m0 in enumerate(uc3):
    for j in range(i, len(uc3)):
        m1 = uc3[j]
        mp = float((0.5 * pvec3[m0] + 0.5 * pvec3[m1]).max())
        if mp >= best_avg and mp >= best_strict: continue
        C, H0, H1 = eval_C_H_single(dist3[m0], dist3[m1], 3)
        if C <= 0.5 * (H0 + H1) + 1e-9:
            if mp < best_avg: best_avg = mp; w_avg = (m0, m1, C, H0, H1)
        if C < 0.5 * (H0 + H1) - 1e-7:
            if mp < best_strict: best_strict = mp; w_st = (m0, m1, C, H0, H1)

print(f"  3-bit UC pairs (C <= (H0+H1)/2): BEST max_j (pA+pB)/2 = {best_avg:.6f}")
if w_avg:
    m0, m1, C, H0, H1 = w_avg
    print(f"    C={C:.5f}, (H0+H1)/2={0.5*(H0+H1):.5f}, H0={H0:.5f}, H1={H1:.5f}")
    print(f"    pA={np.round(pvec3[m0],4)}, pB={np.round(pvec3[m1],4)}, avg={np.round(0.5*(pvec3[m0]+pvec3[m1]),4)}")
    print(f"    A={[bin(u)[2:].zfill(3) for u in range(8) if (m0>>u)&1]}, B={[bin(u)[2:].zfill(3) for u in range(8) if (m1>>u)&1]}")
print(f"  3-bit UC pairs (C < (H0+H1)/2 STRICT): BEST = {best_strict:.6f}")
if w_st:
    m0, m1, C, H0, H1 = w_st
    print(f"    C={C:.5f}, (H0+H1)/2={0.5*(H0+H1):.5f}, pA={np.round(pvec3[m0],4)}, pB={np.round(pvec3[m1],4)}, avg={np.round(0.5*(pvec3[m0]+pvec3[m1]),4)}")

# 2. CONTINUOUS J_3 and J_4 ATTACK ON SYMMETRIZED PRODUCT:
#    Find A, B in J_m such that C(A, B) <= (H(A) + H(B))/2 (or STRICTLY <!) minimizing max_j (p_j(A) + p_j(B))/2!
#    WAIT: ALSO check arbitrary k-tuple (A_1, ..., A_k) -> cyclic product!
from test_reimer_ratio_and_potentials import eval_jensen_padded_L1_and_H, eval_C_pair
print("\n=== 2. CONTINUOUS J_m ATTACK ON SYMMETRIZED PRODUCT (A x B vs B x A): C(A,B) <= (H(A)+H(B))/2 ===", flush=True)
for m in [2, 3, 4]:
    N = 1 << m; B = 512
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    torch.manual_seed(300 + m); rng = np.random.default_rng(300 + m)
    ma = np.ones((B, N)); mb = np.ones((B, N))
    for b in range(B // 4, B):
        pa = (rng.random(N) < rng.uniform(0.25, 0.85)).astype(np.float64)
        pb = (rng.random(N) < rng.uniform(0.25, 0.85)).astype(np.float64)
        if pa.sum() < 2: pa[0] = pa[-1] = 1.0
        if pb.sum() < 2: pb[0] = pb[-1] = 1.0
        ma[b] = pa; mb[b] = pb
    if m == 3:
        for b in range(32):
            ma[b] = [1,0,0,0,1,0,0,1] # {000,100,111}
            mb[b] = [1,1,1,1,0,0,0,1] # {000,001,010,011,111}
    ma_t = torch.tensor(ma); mb_t = torch.tensor(mb)
    la = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    lb = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    opt = torch.optim.Adam([la, lb], lr=0.04)
    best_mp = 9.0; best_cfg = None
    for step in range(900):
        opt.zero_grad()
        ea = torch.exp(la - la.max(dim=1, keepdim=True).values) * ma_t
        A = ea / ea.sum(dim=1, keepdim=True)
        eb = torch.exp(lb - lb.max(dim=1, keepdim=True).values) * mb_t
        Bd = eb / eb.sum(dim=1, keepdim=True)
        va, Ha = eval_jensen_padded_L1_and_H(A, m)
        vb, Hb = eval_jensen_padded_L1_and_H(Bd, m)
        Cab = eval_C_pair(A, Bd, m)
        # Require strictly < (Ha+Hb)/2 - 1e-3 on first half, <= (Ha+Hb)/2 on second half!
        margin = torch.where(torch.arange(B) < B // 2, torch.full_like(Cab, 1e-3), torch.zeros_like(Cab))
        v_sym = Cab - 0.5 * (Ha + Hb) + margin
        v_nt = 0.05 - (Ha + Hb)
        viol = torch.maximum(torch.maximum(va, vb), torch.maximum(v_sym, v_nt))
        pm = 0.5 * (A @ bmat + Bd @ bmat)
        mp = pm.max(dim=1).values
        pen = 10.0 if step < 300 else (60.0 if step < 650 else 300.0)
        loss = (mp + pen * torch.clamp(viol + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol, min=0.0)**2).sum()
        loss.backward(); opt.step()
        if step == 650:
            for g in opt.param_groups: g['lr'] = 0.01
        if step % 25 == 0 or step == 899:
            with torch.no_grad():
                feas = viol <= 1e-5
                if feas.any():
                    fm = torch.where(feas, mp, torch.full_like(mp, 9.0))
                    bi = int(torch.argmin(fm).item())
                    if fm[bi].item() < best_mp:
                        best_mp = fm[bi].item()
                        best_cfg = (A[bi].clone(), Bd[bi].clone(), Cab[bi].item(), Ha[bi].item(), Hb[bi].item(), viol[bi].item())
    print(f"  m={m} (J_{m} symmetrized A x B vs B x A): BEST max_j (pA+pB)/2 = {best_mp:.6f}", flush=True)
    if best_cfg is not None:
        A, Bd, Cab, Ha, Hb, vl = best_cfg
        pA = (A@bmat).numpy(); pB = (Bd@bmat).numpy()
        print(f"    C={Cab:.5f}, Ha={Ha:.5f}, Hb={Hb:.5f}, (Ha+Hb)/2={0.5*(Ha+Hb):.5f}, viol={vl:.2e}")
        print(f"    pA={np.round(pA,4)}, pB={np.round(pB,4)}, avg={np.round(0.5*(pA+pB),4)}")
        if best_mp < 0.499:
            print("    *** COUNTEREXAMPLE TO CONJECTURE J FOUND!! ***")
            print(f"    A={[(bin(u)[2:].zfill(m), round(A[u].item(),4)) for u in range(N) if A[u]>1e-4]}")
            print(f"    B={[(bin(u)[2:].zfill(m), round(Bd[u].item(),4)) for u in range(N) if Bd[u]>1e-4]}")
