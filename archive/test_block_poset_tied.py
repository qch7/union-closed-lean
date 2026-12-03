import math, random, numpy as np

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))

YS = np.linspace(0.0, 1.0, 101)
OR_TABLE = {
    (0,0):0, (0,1):1, (0,2):2,
    (1,0):1, (1,1):1, (1,2):1,
    (2,0):2, (2,1):1, (2,2):2,
}

def close_templates(gens):
    S = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(S)
        for a in lst:
            for b in lst:
                u = tuple(OR_TABLE[(x, y)] for x, y in zip(a, b))
                if u not in S:
                    S.add(u); changed = True
    return list(S)

def eval_block_family(T, w, rng):
    m = len(w)
    es = np.array([sum(w[j] for j in range(m) if t[j] == 2) for t in T], dtype=float)
    H = es.max()
    if H < 1e-6: return None
    dom = [i for i in range(len(T)) if es[i] >= H - 1e-9]
    if len(dom) < 2 and rng.random() < 0.7: return None # strongly bias toward MULTI-template families!
    # Random positive weights on dom (Dirichlet-like)
    raw = np.array([rng.expovariate(1.0) for _ in dom])
    a = raw / raw.sum()
    P = np.zeros(m); s0 = np.zeros(m); s_star = np.zeros(m)
    for j in range(m):
        c0 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 0)
        c1 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 1)
        c2 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 2)
        P[j] = c1 + 0.5 * c2
        phi = c0 * h_np(YS) + c2 * h_np(0.5 + 0.5 * YS)
        s0[j] = phi[0]
        s_star[j] = phi.max()
    return H, P, s0, s_star, len(dom)

def eval_M_block(s0, s_star, w, T_Y):
    best = 0.0; m = len(w)
    for t in T_Y:
        val = 0.0
        for j in range(m):
            if t[j] == 0: val += w[j] * s0[j]
            elif t[j] == 2: val += w[j] * s_star[j]
        if val > best: best = val
    return best

rng = random.Random(2026)
ts = np.linspace(0.0, 1.0, 201)
p1_mask = ts <= 0.5

for name_w, m, w in [
    ("m=5, w=[1,1,1,1,1]", 5, np.array([1.0,1.0,1.0,1.0,1.0])),
    ("m=6, w=[1,1,1,1,1,1]", 6, np.array([1.0,1.0,1.0,1.0,1.0,1.0])),
    ("m=6, w=[1,1,1,1,2,2]", 6, np.array([1.0,1.0,1.0,1.0,2.0,2.0])),
    ("m=7, w=[1]*7", 7, np.ones(7)),
]:
    fams = []
    multi_cnt = 0
    for _ in range(3000):
        k = rng.choice([2, 3, 4, 5])
        # Generate templates with 1 or 2 stars so ties happen constantly!
        gens = []
        nstars = rng.choice([1, 2])
        for _ in range(k):
            t = [rng.choice([0, 1]) for _ in range(m)]
            for pos in rng.sample(range(m), nstars):
                t[pos] = 2
            gens.append(tuple(t))
        T = close_templates(gens)
        if len(T) > 50: continue
        res = eval_block_family(T, w, rng)
        if res is None: continue
        H, P, s0, s_star, ndom = res
        if eval_M_block(s0, s_star, w, T) > H + 1e-6: continue
        if ndom >= 2: multi_cnt += 1
        fams.append((T, H, P, s0, s_star, ndom))
        if len(fams) >= 260: break

    print(f"\n=== [{name_w}] |fams|={len(fams)} (multi-dom={multi_cnt}) ===", flush=True)
    # Precompute M matrix
    F = len(fams)
    H_arr = np.array([f[1] for f in fams])
    P_arr = np.array([f[2] for f in fams])
    M_mat = np.zeros((F, F))
    for i in range(F):
        for j in range(F):
            M_mat[i, j] = eval_M_block(fams[i][3], fams[i][4], w, fams[j][0])

    best_om = 1.0; wit_om = None; cnt_om = 0
    best_bm = 1.0; wit_bm = None; cnt_bm = 0
    best_bp = 1.0; wit_bp = None
    for i in range(F):
        for j in range(F):
            hmin = min(H_arr[i], H_arr[j])
            if M_mat[i, j] <= hmin + 1e-6:
                cnt_om += 1
                vals = np.max((1-ts)[:,None]*P_arr[i][None,:] + ts[:,None]*P_arr[j][None,:], axis=1)
                mv = float(vals.min())
                if mv < best_om - 1e-6:
                    best_om = mv; wit_om = (i, j, float(ts[np.argmin(vals)]))
                if M_mat[j, i] <= hmin + 1e-6:
                    cnt_bm += 1
                    if mv < best_bm - 1e-6:
                        best_bm = mv; wit_bm = (i, j, float(ts[np.argmin(vals)]))
                    vp = float(np.min(np.maximum(ts[p1_mask], vals[p1_mask])))
                    if vp < best_bp - 1e-6:
                        best_bp = vp; wit_bp = (i, j)
    print(f"  M(X,Y)<=min(HX,HY) (ANY t)       : cnt={cnt_om:5d} | MIN max_p = {best_om:.6f}", flush=True)
    if wit_om and best_om < 0.499:
        i, j, t = wit_om
        print(f"    COUNTEREXAMPLE! ndom=({fams[i][5]},{fams[j][5]}) HX={H_arr[i]:.2f} HY={H_arr[j]:.2f} MXY={M_mat[i,j]:.4f} MYX={M_mat[j,i]:.4f} t={t:.3f}", flush=True)
        print(f"    PX={np.round(P_arr[i],3)} | PY={np.round(P_arr[j],3)}", flush=True)
    print(f"  BOTH M(X,Y),M(Y,X)<=min (ANY t)  : cnt={cnt_bm:5d} | MIN max_p = {best_bm:.6f}", flush=True)
    if wit_bm and best_bm < 0.499:
        i, j, t = wit_bm
        print(f"    COUNTEREXAMPLE! ndom=({fams[i][5]},{fams[j][5]}) HX={H_arr[i]:.2f} HY={H_arr[j]:.2f} MXY={M_mat[i,j]:.4f} MYX={M_mat[j,i]:.4f} t={t:.3f}", flush=True)
        print(f"    PX={np.round(P_arr[i],3)} | PY={np.round(P_arr[j],3)}", flush=True)
        print(f"    TX={fams[i][0][:6]}\n    TY={fams[j][0][:6]}", flush=True)
    print(f"  BOTH M(X,Y),M(Y,X)<=min (p1<=0.5): cnt={cnt_bm:5d} | MIN max_p = {best_bp:.6f}", flush=True)
