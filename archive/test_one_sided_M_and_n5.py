import math, random, numpy as np

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))

YS_NP = np.sort(np.unique(np.concatenate([np.linspace(0.0, 1.0, 41), [1e-6, 1e-4, 1e-3, 5e-3, 0.02, 0.05]])))

def compute_phi_profiles(mu, d):
    G = len(YS_NP)
    ms = [None] * (d + 1); ms[d] = mu
    for k in range(d - 1, -1, -1):
        ms[k] = ms[k + 1].reshape(1 << k, 2).sum(axis=1)
    phis = np.zeros((d, G))
    for k in range(d):
        m2 = ms[k + 1].reshape(1 << k, 2)
        mk = ms[k]
        mask = mk > 1e-15
        q = np.zeros_like(mk)
        q[mask] = m2[mask, 1] / mk[mask]
        u = q[:, None] + YS_NP[None, :] * (1.0 - q[:, None])
        phis[k] = (mk[:, None] * h_np(u)).sum(axis=0)
    return phis

def eval_M_from_phi(phis, supp_mask, d):
    bs = [None] * (d + 1); bs[d] = supp_mask.astype(bool)
    for k in range(d - 1, -1, -1):
        bs[k] = bs[k + 1].reshape(1 << k, 2).any(axis=1)
    V = np.zeros(1 << d)
    for k in range(d - 1, -1, -1):
        V2 = V.reshape(1 << k, 2)
        b2 = bs[k + 1].reshape(1 << k, 2)
        V0, V1 = V2[:, 0], V2[:, 1]
        h0, h1 = b2[:, 0], b2[:, 1]
        phi = phis[k]
        cand = phi[None, :] + (1.0 - YS_NP)[None, :] * V0[:, None] + YS_NP[None, :] * V1[:, None]
        V_both = cand.max(axis=1)
        V_only0 = phi[0] + V0
        V_only1 = phi[-1] + V1
        V = np.where(h0 & h1, V_both, np.where(h0, V_only0, np.where(h1, V_only1, 0.0)))
    return float(V[0])

def close_uc(gens):
    s = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for a in lst:
            for b in lst:
                u = a | b
                if u not in s:
                    s.add(u); changed = True
    return tuple(sorted(s))

def run_dbit(d, n_gen=12000, pool_sz=260, seed=42):
    rng = random.Random(seed)
    N = 1 << d
    fams_set = set()
    for _ in range(n_gen):
        k = rng.choice([2, 3, 4, 5, 6])
        gens = rng.sample(range(N), min(k, N))
        if rng.random() < 0.6: gens[0] = 0
        # Also bias toward families with a forced-1 coordinate (adversarial test!)
        if rng.random() < 0.25:
            bit = 1 << rng.randrange(d)
            gens = [g | bit for g in gens]
        f = close_uc(gens)
        if 2 <= len(f) <= N - 1:
            fams_set.add(f)
    # Sort by max_p (and also include forced-1 families!)
    scored = []
    forced1 = []
    for f in fams_set:
        ps = [sum(1 for e in f if (e >> (d - 1 - b)) & 1) / len(f) for b in range(d)]
        if max(ps) >= 0.999:
            forced1.append((sorted(ps)[-2] if d >= 2 else 1.0, len(f), f))
        else:
            scored.append((max(ps), len(f), f))
    scored.sort(); forced1.sort()
    pool = [x[2] for x in scored[:int(pool_sz * 0.7)]] + [x[2] for x in forced1[:int(pool_sz * 0.3)]]
    M = len(pool)
    print(f"\n=== d={d} UC pool M={M} (non-forced={int(pool_sz*0.7)}, forced1={M-int(pool_sz*0.7)}, total gen={len(fams_set)}) ===", flush=True)
    H_arr = np.zeros(M); P_arr = np.zeros((M, d))
    phis_arr = np.zeros((M, d, len(YS_NP))); masks_arr = np.zeros((M, N), dtype=bool)
    for i, elems in enumerate(pool):
        mu = np.zeros(N)
        for e in elems: mu[e] = 1.0 / len(elems); masks_arr[i, e] = True
        H_arr[i] = math.log2(len(elems))
        for b in range(d): P_arr[i, b] = sum(mu[e] for e in elems if (e >> (d - 1 - b)) & 1)
        phis_arr[i] = compute_phi_profiles(mu, d)
    M_pair = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            M_pair[i, j] = eval_M_from_phi(phis_arr[i], masks_arr[j], d)
    print(f"  Sanity diag max(M-H) = {np.max(np.diag(M_pair)-H_arr):.3e}")
    ts = np.linspace(0.0, 1.0, 101)
    p1s = np.linspace(0.0, 0.5, 51)
    for name, fn, grid, cap_p1 in [
        ("ONLY M(X,Y)<=HX (any t)", lambda i,j: M_pair[i,j] <= H_arr[i]+1e-8, ts, False),
        ("ONLY M(X,Y)<=min(HX,HY) (any t)", lambda i,j: M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8, ts, False),
        ("BOTH M(X,Y),M(Y,X)<=min (any t)", lambda i,j: M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8 and M_pair[j,i] <= min(H_arr[i],H_arr[j])+1e-8, ts, False),
        ("BOTH M(X,Y),M(Y,X)<=min (p1<=0.5)", lambda i,j: M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8 and M_pair[j,i] <= min(H_arr[i],H_arr[j])+1e-8, p1s, True),
    ]:
        best = 1.0; wit = None; cnt = 0
        for ix in range(M):
            for iy in range(M):
                if not fn(ix, iy): continue
                cnt += 1
                vals = np.max((1.0 - grid)[:, None] * P_arr[ix][None, :] + grid[:, None] * P_arr[iy][None, :], axis=1)
                if cap_p1:
                    vals = np.maximum(grid, vals)
                mv = float(vals.min())
                if mv < best - 1e-7:
                    best = mv; wit = (ix, iy, float(grid[np.argmin(vals)]))
        print(f"  [{name:34s}] pairs={cnt:5d} | MIN max_p = {best:.6f}", flush=True)
        if wit and best < 0.5 - 1e-5:
            ix, iy, t = wit
            print(f"     X={pool[ix]} (H={H_arr[ix]:.3f}, P={np.round(P_arr[ix],3)})", flush=True)
            print(f"     Y={pool[iy]} (H={H_arr[iy]:.3f}, P={np.round(P_arr[iy],3)}) | t={t:.3f}", flush=True)
            print(f"     M(X,Y)={M_pair[ix,iy]:.4f}, M(Y,X)={M_pair[iy,ix]:.4f}", flush=True)

run_dbit(4, n_gen=12000, pool_sz=260, seed=42)
run_dbit(5, n_gen=15000, pool_sz=220, seed=43)
