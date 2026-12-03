import math, numpy as np, torch

torch.set_num_threads(4)

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def eval_jensen_padded_L1_and_H(mu, n):
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_v = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]; m1 = m2[:, :, 1]; mk = ms[k]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2); idx1 = torch.arange(1, 2 * K, 2)
        C01 = C[:, idx0, idx1]; H0 = H[:, idx0]; H1 = H[:, idx1]
        lr = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))
        vA = torch.where(active, C01 - H1, torch.full_like(C01, -1e9))
        vB = torch.where(active, C01 - H0 - lr, torch.full_like(C01, -1e9))
        max_v = torch.maximum(max_v, torch.maximum(vA, vB).max(dim=1).values)
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                         -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
        H2 = H.view(B, K, 2)
        H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
        if k > 0:
            x = q[:, :, None].expand(B, K, K); y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_v, H[:, 0]

# TEST 1: Does REIMER'S INEQUALITY sum(p_i) >= (1/2) * H(mu) hold for ALL mu in J_n (n = 2, 3, 4)?!
print("=== TEST 1: Does Reimer's Inequality sum(p_i)/H(mu) >= 0.5 hold for ALL mu in J_n? ===", flush=True)
for n in [2, 3, 4]:
    N = 1 << n; B = 256
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    torch.manual_seed(10 + n); rng = np.random.default_rng(10 + n)
    masks = np.ones((B, N), dtype=np.float64)
    for b in range(B // 2, B):
        m = (rng.random(N) < rng.uniform(0.3, 0.85)).astype(np.float64)
        if m.sum() < 2: m[0] = m[-1] = 1.0
        masks[b] = m
    mt = torch.tensor(masks)
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.04)
    best_r = 9.0; best_info = None
    for step in range(600):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * mt
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol, H = eval_jensen_padded_L1_and_H(mu, n)
        p = mu @ bmat
        ratio = p.sum(dim=1) / torch.clamp(H, min=0.05)
        v_all = torch.maximum(viol, 0.05 - H)
        pen = 15.0 if step < 200 else (80.0 if step < 400 else 300.0)
        loss = (ratio + pen * torch.clamp(v_all + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 599:
            with torch.no_grad():
                feas = v_all <= 1e-5
                if feas.any():
                    fr = torch.where(feas, ratio, torch.full_like(ratio, 9.0))
                    bi = int(torch.argmin(fr).item())
                    if fr[bi].item() < best_r:
                        best_r = fr[bi].item()
                        best_info = (p[bi].numpy().copy(), H[bi].item(), mu[bi].numpy().copy())
    print(f"  n={n}: MIN sum(p_i)/H(mu) over J_{n} = {best_r:.6f} | p={np.round(best_info[0],4)}, H={best_info[1]:.4f}")

# TEST 2: Does Conjecture HP (high-p ordered S(F)/H(F) >= 0.5) hold on Frankl-extremal / low-max_p UC families on n=5, 6, 7?
print("\n=== TEST 2: SA Attack on Conjecture HP (high-p order S/H >= 0.5) on n=5, 6, 7 UC families ===", flush=True)
def eval_HP(elems, n):
    M = len(elems)
    if M <= 1: return 1.0, np.zeros(n)
    arr = np.array(elems, dtype=np.int64)
    bits = np.stack([((arr >> (n - 1 - k)) & 1) for k in range(n)], axis=1)
    p = bits.mean(axis=0)
    # Sort descending by p (high-p first!)
    ord_p = np.argsort(-p, kind='stable')
    bits_s = bits[:, ord_p]
    p_s = p[ord_p]
    # Pack sorted bits to int keys
    arr_s = np.zeros(M, dtype=np.int64)
    for k in range(n):
        arr_s = (arr_s << 1) | bits_s[:, k]
    order = np.argsort(arr_s)
    arr_s = arr_s[order]; bits_s = bits_s[order]
    S = 0.0; H = 0.0
    for k in range(n):
        if k == 0:
            Hk = h_s(float(p_s[0]))
        else:
            pref = arr_s >> (n - k)
            changes = np.concatenate([[0], np.where(pref[1:] != pref[:-1])[0] + 1, [M]])
            Hk = 0.0
            for a, b in zip(changes[:-1], changes[1:]):
                cnt = b - a
                if cnt <= 1: continue
                ones = int(bits_s[a:b, k].sum())
                if 0 < ones < cnt: Hk += (cnt / M) * h_s(ones / cnt)
        S += p_s[k] * Hk; H += Hk
    return S / H, p_s

# First check famous Poonen / Frankl-tight constructions + random & SA UC families!
def uc_closure(gens, add_empty=True):
    F = {0} if add_empty else set()
    for g in gens:
        F = F | {x | g for x in F} | {g}
    return sorted(F)

rng = np.random.default_rng(2026)
for n in [5, 6, 7]:
    best_r = 9.0; best_info = None
    best_tight_r = 9.0; best_tight_info = None
    # 500 random starts + 100 SA chains minimizing high-p S/H!
    for trial in range(400):
        k = int(rng.integers(2, n + 3))
        gens = [int(rng.integers(1, 1 << n)) for _ in range(k)]
        F = uc_closure(gens, add_empty=(rng.random() < 0.85))
        if len(F) < 2 or len(F) > 128: continue
        r, ps = eval_HP(F, n)
        if r < best_r: best_r = r; best_info = (len(F), ps, F)
        if ps[0] <= 0.5001 and r < best_tight_r:
            best_tight_r = r; best_tight_info = (len(F), ps, F)
    # SA starting from 20 best/random generator sets
    for sa in range(30):
        k = int(rng.integers(3, n + 3))
        gens = [int(rng.integers(1, 1 << n)) for _ in range(k)]
        F = uc_closure(gens, True)
        cur_r, cur_p = eval_HP(F, n) if len(F) >= 2 else (1.0, np.zeros(n))
        for step in range(80):
            new_gens = list(gens)
            act = int(rng.integers(0, 3))
            if act == 0 and len(new_gens) > 2:
                new_gens.pop(int(rng.integers(0, len(new_gens))))
            elif act == 1 and len(new_gens) < n + 4:
                new_gens.append(int(rng.integers(1, 1 << n)))
            else:
                idx_m = int(rng.integers(0, len(new_gens)))
                new_gens[idx_m] ^= (1 << int(rng.integers(0, n)))
                if new_gens[idx_m] == 0: new_gens[idx_m] = 1
            F2 = uc_closure(new_gens, True)
            if len(F2) < 2 or len(F2) > 96: continue
            r2, p2 = eval_HP(F2, n)
            if r2 < best_r: best_r = r2; best_info = (len(F2), p2, F2)
            if p2[0] <= 0.5001 and r2 < best_tight_r:
                best_tight_r = r2; best_tight_info = (len(F2), p2, F2)
            T = 0.02 * (1.0 - step / 80.0) + 1e-4
            if r2 < cur_r or rng.random() < math.exp((cur_r - r2) / T):
                gens, cur_r, cur_p = new_gens, r2, p2
    print(f"  n={n}: MIN high-p S/H = {best_r:.6f} (|F|={best_info[0]}, p={np.round(best_info[1],3)})")
    if best_tight_info:
        print(f"       MIN among max_p<=0.5: S/H = {best_tight_r:.6f} (|F|={best_tight_info[0]}, p={np.round(best_tight_info[1],3)})")
