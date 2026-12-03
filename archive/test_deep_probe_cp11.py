import math, random, numpy as np, torch

torch.set_num_threads(4)

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def chain_H(elems, order):
    m = 0; prev = 0.0; out = []
    for b in order:
        m |= (1 << b)
        cur = sub_H_fast(elems, m)
        out.append(cur - prev)
        prev = cur
    return out

def pH_dec(elems, n):
    N = len(elems)
    if N <= 1: return 1.0, []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    hs = chain_H(elems, order)
    H = math.log2(N)
    return sum(hs[i] * ps[order[i]] for i in range(n)) / H, [ps[b] for b in order]

def close_uc(gens, cap=4096):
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

# ==============================================================================
# TEST 1: EXHAUSTIVE CHECK OF KNOWN HARD FAMILIES + POONEN/RENAUD CONSTRUCTIONS
# ==============================================================================
print("=== TEST 1: UNIQUE-ABUNDANT & EXTREMAL UC FAMILIES ===")
# Note: Suppose F has unique abundant element b0 (so p_b0 >= 0.5, all other p_j < 0.5).
# By Frankl's folklore / Poonen (1992): Can p_1 be close to 0.5 while p_2 < 0.5?
# Try SA directly minimizing:
#   score(F) = p_1 + 10 * max(0, p_2 - 0.4999)
# AND minimizing:
#   score2(F) = pH_dec(F)
# over generator sets of size 3..12 on n = 5, 6, 7, 8, 9, 10!

rng = random.Random(777)

def sa_search(n, mode="pH_dec", restarts=20, steps=600, max_size=512):
    best_val = 9.0
    best_info = None
    for r in range(restarts):
        k = rng.randint(3, min(10, n + 2))
        gens = [0] + rng.sample(range(1, 1 << n), k)
        fam = close_uc(gens, cap=max_size)
        if fam is None or len(fam) < 3:
            continue
        def eval_f(f):
            N = len(f)
            ps = [sum(1 for e in f if (e >> b) & 1) / N for b in range(n)]
            order = sorted(range(n), key=lambda b: -ps[b])
            p_ord = [ps[b] for b in order]
            if mode == "pH_dec":
                hs = chain_H(f, order)
                H = math.log2(N)
                val = sum(hs[i] * p_ord[i] for i in range(n)) / H
                return val, val, p_ord
            else:
                # unique abundant hunt: want p_ord[1] < 0.5 and p_ord[0] as small as possible!
                pen = 20.0 * max(0.0, p_ord[1] - 0.499999)
                score = p_ord[0] + pen
                return score, p_ord[0], p_ord

        cur_score, cur_metric, cur_p = eval_f(fam)
        if mode == "pH_dec" and cur_metric < best_val:
            best_val = cur_metric; best_info = (len(fam), cur_p[:6], list(gens))
        elif mode == "unique" and cur_p[1] < 0.5 and cur_metric < best_val:
            best_val = cur_metric
            val_pH, _ = pH_dec(fam, n)
            best_info = (len(fam), val_pH, [round(x, 4) for x in cur_p[:6]], list(gens))

        for s in range(steps):
            T = 0.03 * (0.01 ** (s / steps))
            # Mutate gens: add, remove, or flip a bit in a generator
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 16:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                idx = rng.randint(1, len(ng) - 1) # keep 0
                ng.pop(idx)
            else:
                idx = rng.randint(1, len(ng) - 1)
                bit = rng.randint(0, n - 1)
                nx = ng[idx] ^ (1 << bit)
                if nx > 0 and nx not in ng:
                    ng[idx] = nx
            nfam = close_uc(ng, cap=max_size)
            if nfam is None or len(nfam) < 3:
                continue
            ns, nm, np_ord = eval_f(nfam)
            if ns < cur_score or rng.random() < math.exp((cur_score - ns) / max(T, 1e-9)):
                gens = ng; fam = nfam; cur_score = ns; cur_metric = nm; cur_p = np_ord
                if mode == "pH_dec" and nm < best_val:
                    best_val = nm; best_info = (len(fam), [round(x, 4) for x in np_ord[:6]], list(gens))
                elif mode == "unique" and np_ord[1] < 0.5 and nm < best_val:
                    best_val = nm
                    val_pH, _ = pH_dec(fam, n)
                    best_info = (len(fam), round(val_pH, 6), [round(x, 4) for x in np_ord[:6]], list(gens))
    return best_val, best_info

for n in [5, 6, 7, 8, 9]:
    v1, i1 = sa_search(n, mode="pH_dec", restarts=15, steps=400, max_size=512)
    v2, i2 = sa_search(n, mode="unique", restarts=25, steps=500, max_size=512)
    print(f"n={n}: MIN pH_dec = {v1:.6f} (|F|={i1[0] if i1 else 0}, p={i1[1] if i1 else []}) | UNIQUE-ABUNDANT MIN p_1 = {v2:.6f} (info={i2[:3] if i2 else None})")

# ==============================================================================
# TEST 2: CONJECTURE H-P^dec ON M_4^cross AND M_3^01 (CONTINUOUS OPTIMIZATION!)
# ==============================================================================
print("\n=== TEST 2: CONJECTURE H-P^dec ON M_3^01 AND M_4^cross ===")
def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def compute_M_ind_pair(muA, suppB, m, G=35):
    N = muA.shape[0]
    YS = torch.linspace(0.0, 1.0, G, dtype=torch.float64)
    V = torch.zeros((N, 1 << m), dtype=torch.float64)
    has = suppB.clone()
    ms = [None] * (m + 1); ms[m] = muA
    for k in range(m - 1, -1, -1):
        ms[k] = ms[k + 1].view(N, 1 << k, 2).sum(dim=2)
    for k in range(m - 1, -1, -1):
        K = 1 << k; m2 = ms[k + 1].view(N, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        q3 = q.unsqueeze(2); ys3 = YS.view(1, 1, G)
        r = q3 + ys3 - q3 * ys3
        phi = (mk.unsqueeze(2) * h_t(r)).sum(dim=1)
        V2 = V.view(N, K, 2); b2 = has.view(N, K, 2)
        has = b2[:, :, 0] | b2[:, :, 1]
        cand = phi.unsqueeze(1) + (1.0 - YS).view(1, 1, G) * V2[:, :, 0:1] + YS.view(1, 1, G) * V2[:, :, 1:2]
        V = torch.where(
            b2[:, :, 0] & b2[:, :, 1], cand.max(dim=2).values,
            torch.where(b2[:, :, 0], phi[:, 0:1] + V2[:, :, 0],
                        torch.where(b2[:, :, 1], phi[:, -1:] + V2[:, :, 1], torch.zeros_like(V2[:, :, 0])))
        )
    return V[:, 0]

def compute_chain_H(mu, n):
    B = mu.shape[0]
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1):
        ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    H_step = []
    for k in range(n):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H_step.append((mk * h_t(q)).sum(dim=1))
    H_step = torch.stack(H_step, dim=1)
    H_lvl = [None]*(n+1); H_lvl[n] = torch.zeros((B, 1<<n), dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k+1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1-q)*H2[:,:,0] + q*H2[:,:,1]
    return ms, H_lvl, H_step

def opt_M_pH(n=3, mode="M01", enforce_dec=True, B=192, steps=350, seed=42):
    torch.manual_seed(seed)
    N = 1 << n; idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n-1-k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    masks = (torch.rand((B, N)) < 0.6).to(torch.float64)
    masks[:B//3] = 1.0
    for i in range(B):
        if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, N-1] = 1.0
    logits = (torch.randn((B, N), dtype=torch.float64)*1.2).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        ms, H_lvl, H_step = compute_chain_H(mu, n)
        viols = [0.15 - H_lvl[0][:, 0]]
        for k in range(n):
            m = n - k; K = 1 << k; sub_sz = 1 << m
            mu_sub = mu.view(B, K, sub_sz); mk = ms[k]; active = mk > 1e-7
            if mode == "Mcross":
                mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
                M_self = compute_M_ind_pair(mu_norm.reshape(B*K, sub_sz), (mu_sub > 1e-8).reshape(B*K, sub_sz), m).view(B, K)
                viols.append(torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0)).max(dim=1).values)
            if m >= 2:
                half = 1 << (m - 1); mu_sub2 = mu_sub.view(B, K, 2, half)
                m0 = ms[k+1].view(B, K, 2)[:,:,0]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
                both = (m0 > 1e-7) & (m1 > 1e-7)
                mu0 = mu_sub2[:,:,0,:] / torch.where(m0>1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
                M01 = compute_M_ind_pair(mu0.reshape(B*K, half), (mu_sub2[:,:,1,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                H0 = H_lvl[k+1].view(B, K, 2)[:,:,0]; H1 = H_lvl[k+1].view(B, K, 2)[:,:,1]
                q = torch.where(both, m1/(m0+m1), torch.full_like(m0, 0.5))
                rhs = torch.minimum(H1, H0 + torch.log2(torch.clamp(q,1e-9,1-1e-9)/torch.clamp(1-q,1e-9,1-1e-9)))
                viols.append(torch.where(both, M01 - rhs, torch.full_like(M01, -10.0)).max(dim=1).values)
                if mode == "Mcross":
                    mu1 = mu_sub2[:,:,1,:] / torch.where(m1>1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
                    M10 = compute_M_ind_pair(mu1.reshape(B*K, half), (mu_sub2[:,:,0,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                    viols.append(torch.where(both, M10 - rhs, torch.full_like(M10, -10.0)).max(dim=1).values)
        p = mu @ bmat
        if enforce_dec:
            for k in range(n - 1):
                viols.append(p[:, k+1] - p[:, k])
        viol = torch.stack(viols, dim=1).max(dim=1).values
        pH = (H_step * p).sum(dim=1) / torch.clamp(H_lvl[0][:, 0], min=1e-6)
        pen = 20.0 if step < 120 else (100.0 if step < 240 else 400.0)
        loss = (pH + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, pH, torch.full_like(pH, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H_step[bi].numpy().copy(), H_lvl[0][bi, 0].item())
    print(f"  [n={n} {mode:6s} dec={str(enforce_dec):5s}] MIN pH = {best:.6f} | wit={('p='+str(np.round(wit[0],4))+' H='+str(round(wit[2],4))) if wit else None}")

opt_M_pH(n=3, mode="M01", enforce_dec=True, B=192, steps=350)
opt_M_pH(n=3, mode="M01", enforce_dec=False, B=192, steps=350)
opt_M_pH(n=3, mode="Mcross", enforce_dec=False, B=192, steps=350)
opt_M_pH(n=4, mode="Mcross", enforce_dec=True, B=128, steps=300)
opt_M_pH(n=4, mode="M01", enforce_dec=True, B=128, steps=300)
