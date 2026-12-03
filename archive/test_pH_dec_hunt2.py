import math, random, numpy as np, torch

torch.set_num_threads(4)

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def eval_pH_dec(elems, n):
    N = len(elems)
    H_tot = math.log2(N)
    if H_tot < 1e-12: return 1.0, []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    m = 0; prev_H = 0.0; num = 0.0
    for b in order:
        m |= (1 << b)
        cur_H = sub_H_fast(elems, m)
        dh = cur_H - prev_H
        prev_H = cur_H
        num += dh * ps[b]
    return num / H_tot, sorted(ps, reverse=True)

def close_uc(gens, cap=2000):
    s = set(gens); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# 1. Hunt for UC families with ONLY ONE element >= 1/2 (or second-largest p_2 < 1/2), minimizing p_H(dec) AND minimizing p_1!
#    NOTE: Earlier SA had objective = p_H(dec), which got trapped in trivial cubes with p_H = 0.5000!
#    Now we ADD a penalty to push away from cubes (minimize p_H(dec) when p_2 < 0.5, or minimize p_H(dec) + 0.2 * max(0, p_2 - 0.49))!
rng = random.Random(2027)
for n in [6, 7, 8, 9, 10]:
    best_pH = 2.0; wit_pH = None
    best_single = (2.0, 2.0); wit_s = None
    N_sp = 1 << n
    for rs in range(12):
        # Start with a known 1-abundant family: {0} U {1} x F1
        gens = [0] + [(1 << (n-1)) | (1 << b) for b in range(min(4, n-1))] + [rng.randrange(1, 1 << (n-1)) for _ in range(2)]
        f = close_uc(gens, cap=1000)
        if f is None or len(f) < 3: continue
        def obj_fn(fam):
            v, ps = eval_pH_dec(fam, n)
            # Guide toward families with p2 < 0.5 (non-cube!)
            p2 = ps[1] if len(ps) > 1 else 0.0
            return v + 0.5 * max(0.0, p2 - 0.48), v, ps
        cur_o, cur_v, cur_ps = obj_fn(f)
        for step in range(1500):
            ng = list(gens)
            r = rng.random()
            if r < 0.35 and len(ng) < 12:
                w = rng.choice([1, 2, 2, 3, 3, 4])
                x = 0
                for b in rng.sample(range(n), min(w, n)): x |= (1 << b)
                ng.append(x)
            elif r < 0.65 and len(ng) > 2:
                ng.pop(rng.randrange(len(ng)))
            else:
                idx = rng.randrange(len(ng))
                ng[idx] ^= (1 << rng.randrange(n))
            nf = close_uc(ng, cap=1000)
            if nf is None or len(nf) < 3: continue
            no, nv, nps = obj_fn(nf)
            T = 0.015 * (1.0 - step / 1500) + 1e-5
            if no < cur_o or rng.random() < math.exp((cur_o - no) / T):
                gens = ng; f = nf; cur_o, cur_v, cur_ps = no, nv, nps
                if nv < best_pH:
                    best_pH = nv; wit_pH = (len(nf), nps, list(ng))
                if len(nps) > 1 and nps[1] < 0.5 - 1e-9:
                    if nv < best_single[0]:
                        best_single = (nv, nps[0]); wit_s = (len(nf), nps, list(ng))
    print(f"[n={n:2d}] best_pH={best_pH:.6f} | best 1-abundant (p2<0.5): pH={best_single[0]:.6f}, p1={best_single[1]:.4f}", flush=True)
    if wit_s:
        print(f"       1-abundant wit: |F|={wit_s[0]}, ps={np.round(wit_s[1][:7], 4)}", flush=True)
    if best_pH < 0.5 - 1e-6:
        print(f"       *** COUNTEREXAMPLE TO H-P^dec! *** |F|={wit_pH[0]}, ps={np.round(wit_pH[1], 4)}, gens={wit_pH[2]}", flush=True)

# 2. ALSO TEST KNOWN FRANKL-HARD FAMILIES:
#    (a) Poonen-type / K_3-based: F0 = {empty, 23, 24, 34, 234} (size 5), F1 = ...
#    (b) Complement of a graph / hypergraph: for a graph G on n vertices, F = {S : S contains an edge} U {empty}? No, that has p > 0.5.
#    (c) What about the famous "2nd-smallest max_p among single-abundant families" — Wait:
#        F = closure of { {1}, {2,3,4}, {2,3,5}, ... }?
#    (d) TEST: Does Conjecture H-P^dec hold on CONTINUOUS M_3^cross?!
def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

YS = torch.sort(torch.cat([
    torch.linspace(0.0, 1.0, 21, dtype=torch.float64),
    torch.tensor([1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05], dtype=torch.float64)
])).values

def compute_M_ind_pair(mu_A, mask_B, m):
    B = mu_A.shape[0]; G = YS.shape[0]
    ms = [None]*(m+1); ms[m] = mu_A
    bs = [None]*(m+1); bs[m] = mask_B
    for k in range(m-1, -1, -1):
        ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
        bs[k] = bs[k+1].view(B, 1<<k, 2).any(dim=2)
    V = torch.zeros((B, 1<<m), dtype=torch.float64)
    for k in range(m-1, -1, -1):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        phi = (mk.unsqueeze(2)*h_t(q.unsqueeze(2)+YS.view(1,1,G)*(1-q.unsqueeze(2)))).sum(dim=1)
        V2 = V.view(B, K, 2); b2 = bs[k+1].view(B, K, 2)
        cand = phi.unsqueeze(1) + (1-YS).view(1,1,G)*V2[:,:,0:1] + YS.view(1,1,G)*V2[:,:,1:2]
        V = torch.where(b2[:,:,0]&b2[:,:,1], cand.max(dim=2).values,
                        torch.where(b2[:,:,0], phi[:,0:1]+V2[:,:,0], torch.where(b2[:,:,1], phi[:,-1:]+V2[:,:,1], torch.zeros_like(V2[:,:,0]))))
    return V[:, 0]

def compute_chain_H(mu, n):
    # Returns H_step (B, n) where H_step[:, k] = H(A_k | A_<k), and H_lvl
    B = mu.shape[0]
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1):
        ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    H_step = []
    for k in range(n):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H_step.append((mk * h_t(q)).sum(dim=1))
    H_step = torch.stack(H_step, dim=1) # (B, n)
    H_lvl = [None]*(n+1); H_lvl[n] = torch.zeros((B, 1<<n), dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k+1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1-q)*H2[:,:,0] + q*H2[:,:,1]
    return ms, H_lvl, H_step

def test_M3_pH(n=3, B=256, steps=400, seed=9):
    torch.manual_seed(seed)
    N = 1<<n; idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n-1-k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    masks = (torch.rand((B, N)) < 0.6).to(torch.float64)
    masks[:B//3] = 1.0
    for i in range(B):
        if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, N-1] = 1.0
    logits = (torch.randn((B, N), dtype=torch.float64)*1.2).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best_fixed = 9.0; best_dec = 9.0; wit_dec = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        ms, H_lvl, H_step = compute_chain_H(mu, n)
        viols = [0.1 - H_lvl[0][:, 0]]
        for k in range(n):
            m = n-k; K = 1<<k; sub_sz = 1<<m
            mu_sub = mu.view(B, K, sub_sz); mk = ms[k]; active = mk > 1e-7
            mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
            M_self = compute_M_ind_pair(mu_norm.reshape(B*K, sub_sz), (mu_sub > 1e-8).reshape(B*K, sub_sz), m).view(B, K)
            viols.append(torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0)).max(dim=1).values)
            if m >= 2:
                half = 1<<(m-1); mu_sub2 = mu_sub.view(B, K, 2, half)
                m0 = ms[k+1].view(B, K, 2)[:,:,0]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
                both = (m0 > 1e-7) & (m1 > 1e-7)
                mu0 = mu_sub2[:,:,0,:] / torch.where(m0>1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
                mu1 = mu_sub2[:,:,1,:] / torch.where(m1>1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
                M01 = compute_M_ind_pair(mu0.reshape(B*K, half), (mu_sub2[:,:,1,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                M10 = compute_M_ind_pair(mu1.reshape(B*K, half), (mu_sub2[:,:,0,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                H0 = H_lvl[k+1].view(B, K, 2)[:,:,0]; H1 = H_lvl[k+1].view(B, K, 2)[:,:,1]
                q = torch.where(both, m1/(m0+m1), torch.full_like(m0, 0.5))
                rhs = torch.minimum(H1, H0 + torch.log2(torch.clamp(q,1e-9,1-1e-9)/torch.clamp(1-q,1e-9,1-1e-9)))
                viols.append(torch.where(both, M01 - rhs, torch.full_like(M01, -10.0)).max(dim=1).values)
                viols.append(torch.where(both, M10 - rhs, torch.full_like(M10, -10.0)).max(dim=1).values)
        p = mu @ bmat
        # Enforce decreasing order p_0 >= p_1 >= ... >= p_{n-1} so fixed order IS decreasing order!
        for k in range(n - 1):
            viols.append(p[:, k+1] - p[:, k])
        viol = torch.stack(viols, dim=1).max(dim=1).values
        pH = (H_step * p).sum(dim=1) / torch.clamp(H_lvl[0][:, 0], min=1e-6)
        pen = 20.0 if step < 150 else (100.0 if step < 300 else 400.0)
        loss = (pH + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, pH, torch.full_like(pH, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best_dec:
                        best_dec = fo[bi].item()
                        wit_dec = (p[bi].numpy().copy(), H_step[bi].numpy().copy(), mu[bi].numpy().copy())
    print(f"[CONT M_{n}^cross (p_1>=...>=p_n)] MIN pH_dec = {best_dec:.6f}")
    if wit_dec:
        print(f"   p={np.round(wit_dec[0],4)}, H_step={np.round(wit_dec[1],4)}")

test_M3_pH(n=3, B=256, steps=400, seed=9)
