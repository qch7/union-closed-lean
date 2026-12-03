import math, random, numpy as np

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))

YS = np.linspace(0.0, 1.0, 101)

# 1. Verify our d=8 exact UC counterexample to ONLY M(X, Y) <= H(X):
# X = ({0,1}^4 x 0^3 x 0) U (1^4 x {0,1}^3 x 0), |X| = 23
# Y = 0^4 x 1^3 x {0,1}, |Y| = 2
X_elems = [a << 4 for a in range(16)] + [(15 << 4) | (b << 1) for b in range(8)]
X_elems = sorted(set(X_elems))
Y_elems = [(7 << 1) | c for c in range(2)]
# Check UC
for name, E in [("X", X_elems), ("Y", Y_elems)]:
    S = set(E)
    assert all((u | v) in S for u in E for v in E), f"{name} not UC!"
HX = math.log2(len(X_elems)); HY = math.log2(len(Y_elems))
PX = np.array([sum(1 for e in X_elems if (e >> (7 - k)) & 1) / len(X_elems) for k in range(8)])
PY = np.array([sum(1 for e in Y_elems if (e >> (7 - k)) & 1) / len(Y_elems) for k in range(8)])
# Exact M_ind(X, supp(Y))
muX = np.zeros(256)
for e in X_elems: muX[e] = 1.0 / len(X_elems)
maskY = np.zeros(256, dtype=bool)
for e in Y_elems: maskY[e] = True

def exact_M(mu, mask, d):
    ms = [None]*(d+1); ms[d] = mu
    bs = [None]*(d+1); bs[d] = mask
    for k in range(d-1, -1, -1):
        ms[k] = ms[k+1].reshape(1<<k, 2).sum(axis=1)
        bs[k] = bs[k+1].reshape(1<<k, 2).any(axis=1)
    V = np.zeros(1<<d)
    for k in range(d-1, -1, -1):
        m2 = ms[k+1].reshape(1<<k, 2); mk = ms[k]
        q = np.where(mk > 1e-15, m2[:,1]/np.where(mk>1e-15, mk, 1.0), 0.0)
        u = q[:,None] + YS[None,:]*(1.0 - q[:,None])
        phi = (mk[:,None]*h_np(u)).sum(axis=0)
        V2 = V.reshape(1<<k, 2); b2 = bs[k+1].reshape(1<<k, 2)
        cand = phi[None,:] + (1.0-YS)[None,:]*V2[:,0:1] + YS[None,:]*V2[:,1:2]
        V = np.where(b2[:,0] & b2[:,1], cand.max(axis=1),
                     np.where(b2[:,0], phi[0]+V2[:,0], np.where(b2[:,1], phi[-1]+V2[:,1], 0.0)))
    return float(V[0])

MXY = exact_M(muX, maskY, 8)
ts = np.linspace(0, 1, 1001)
min_max_p = np.min(np.max((1-ts)[:,None]*PX[None,:] + ts[:,None]*PY[None,:], axis=1))
best_t = ts[np.argmin(np.max((1-ts)[:,None]*PX[None,:] + ts[:,None]*PY[None,:], axis=1))]
print(f"[d=8 EXACT UC COUNTEREXAMPLE TO ONLY M(X,Y)<=HX]")
print(f"  |X|={len(X_elems)} (HX={HX:.6f}), |Y|={len(Y_elems)} (HY={HY:.6f})")
print(f"  M(X, Y) = {MXY:.6f} <= HX = {HX:.6f} (slack = {HX - MXY:.6f})")
print(f"  min_t max_p = {min_max_p:.6f} at t={best_t:.4f} | PX={np.round(PX,4)} | PY={np.round(PY,4)}")

# 2. NOW TEST ASYMPTOTIC BLOCK-CUBE UC FAMILIES ON m=4,5 BLOCKS!
# A block-cube UC family on m blocks (dimensions d_0..d_{m-1}) is specified by a finite set of
# "templates" T_r in {0, 1, *}^m (where * means {0,1}^{d_j}, 0 means 0^{d_j}, 1 means 1^{d_j}),
# closed under coordinatewise OR with 0|0=0, 0|*=*, *|*=*, 1|anything=1!
# Wait: each template T_r has size 2^{sum_{j: T_{r,j}=*} d_j}!
# As dimensions scale by K (d_j = K * w_j), ONLY the templates with MAXIMAL sum_{j: T_{r,j}=*} w_j survive
# with non-zero weight alpha_r! (By adding O(1) to individual d_j, ANY positive weights alpha_r on the
# maximal-entropy templates can be realized by genuine uniform UC families!)
# WAIT A SECOND! That's SO CLEAN!
# Given ANY UC set of templates T in {0, 1, *}^m with positive weights alpha_r on templates of EQUAL max entropy H:
#   - Every template r has sum_{j: T[r,j]='*'} w_j = H_X!
#   - For any pair of templates r1, r2, their bitwise-OR (0|0=0, 0|*=*, *|*=*, 1|x=1) must have
#     sum_{j: (r1|r2)[j]='*'} w_j <= H_X (and if = H_X, it MUST be in T with positive weight)!
#   - Actually even simpler: generate ANY UC family of templates on {0, 1, *}^m, pick weights w_j >= 0,
#     compute entropies e_r = sum_{j: T[r,j]='*'} w_j, let H = max_r e_r, and assign ARBITRARY positive
#     weights alpha_r (sum=1) to all r achieving e_r == H (Wait: for true uniform UC, if e_r = H - delta_r,
#     adjusting d_j shifts ALL templates using j together; even stronger: allowing ARBITRARY weights alpha_r
#     on maximal templates is a SUPERSET of uniform UC, so if even THAT holds >= 0.5, uniform UC holds too!).
# Let's compute EXACT asymptotic M_ind(X, supp(Y)) for two block-cube families X, Y!
# For each block j in 0..m-1 of size w_j:
#   In X, each template r has X_{r,j} in {0, 1, *}, meaning q_j = 0, 1, or 1/2!
#   So phi_j^X(y) = sum_r alpha_r * [ (T_X[r,j]==0)*h(y) + (T_X[r,j]=='*')*h((1+y)/2) + (T_X[r,j]==1)*0 ]!
#   In supp(Y), Y chooses ONE template s in T_Y (Wait: or a mixture of templates in T_Y?
#   Since blocks are K*w_j bits long, within each block j, if template s has '*', nu can pick ANY y in [0,1],
#   getting w_j * max_y phi_j^X(y); if s has '0', gets w_j * phi_j^X(0); if s has '1', gets w_j * phi_j^X(1)=0!
#   And across templates s in T_Y, the tree splits at O(1) bits or block boundaries, so nu simply picks
#   the SINGLE template s in T_Y maximizing sum_j w_j * score_j(s_j)!!
#   WAIT: CHECK THAT! If Y has two templates s1, s2 that differ at block j (say s1_j='0', s2_j='1'),
#   then on the FIRST bit of block j, nu can mix between s1 and s2, which only affects 1 bit out of K*w_j!
#   After 1 bit, nu is committed to either s1 or s2!
#   So as K -> inf, (1/K) M_ind(X, supp(Y)) = max_{s in T_Y} sum_{j=0}^{m-1} w_j * score_j^X(s_j),
#   where score_j^X(0) = phi_j^X(0), score_j^X(1) = 0, score_j^X('*') = max_{y in [0,1]} phi_j^X(y)!!
#   WAIT A SECOND!! WHAT AN INSANELY CLEAN FORMULA!!

OR_TABLE = {
    (0,0):0, (0,1):1, (0,2):2,
    (1,0):1, (1,1):1, (1,2):1,
    (2,0):2, (2,1):1, (2,2):2,
} # 0='0', 1='1', 2='*'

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

def eval_block_family(T, w, alphas=None):
    # Compute e_r = sum w_j for j where T[r][j]==2
    m = len(w)
    es = np.array([sum(w[j] for j in range(m) if t[j] == 2) for t in T], dtype=float)
    H = es.max()
    # Keep templates with e_r >= H - 1e-9 as dominant
    dom = [i for i in range(len(T)) if es[i] >= H - 1e-9]
    if alphas is None:
        a = np.ones(len(dom)) / len(dom)
    else:
        a = alphas / alphas.sum()
    # Marginals P[j] = sum_{idx} a[idx] * (0 if 0, 1 if 1, 0.5 if 2)
    P = np.zeros(m)
    # phi scores per block j: score0, score1=0, score_star
    s0 = np.zeros(m); s_star = np.zeros(m)
    for j in range(m):
        c0 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 0)
        c1 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 1)
        c2 = sum(a[k] for k, i in enumerate(dom) if T[i][j] == 2)
        P[j] = c1 + 0.5 * c2
        phi = c0 * h_np(YS) + c2 * h_np(0.5 + 0.5 * YS)
        s0[j] = phi[0]
        s_star[j] = phi.max()
    return H, P, s0, s_star

def eval_M_block(s0, s_star, w, T_Y):
    best = 0.0
    m = len(w)
    for t in T_Y:
        val = 0.0
        for j in range(m):
            if t[j] == 0: val += w[j] * s0[j]
            elif t[j] == 2: val += w[j] * s_star[j]
        if val > best: best = val
    return best

# Randomized stress test of 100,000 random UC block-cube pairs (X, Y) on m=4, 5, 6 blocks!
rng = random.Random(123)
for m in [4, 5, 6]:
    # Generate 400 random UC template families on m blocks with random weights w!
    best_one_min = 1.0; wit_om = None
    best_both_min = 1.0; wit_bm = None
    best_both_p1 = 1.0; wit_bp = None
    cnt_om = 0; cnt_bm = 0
    for trial in range(400):
        w = np.array([rng.uniform(0.1, 3.0) for _ in range(m)])
        # Build 40 random UC families sharing this w
        fams = []
        for _ in range(30):
            k = rng.choice([2, 3, 4])
            gens = [tuple(rng.choice([0, 1, 2]) for _ in range(m)) for _ in range(k)]
            T = close_templates(gens)
            if len(T) > 40: continue
            # Try 2 random alpha weightings on dominant templates
            H, P, s0, s_star = eval_block_family(T, w)
            if H < 1e-6: continue
            # Verify self M_ind(X, T) <= H + 1e-6! (True for genuine uniform UC, check!)
            if eval_M_block(s0, s_star, w, T) > H + 1e-5: continue
            fams.append((T, H, P, s0, s_star))
        for i in range(len(fams)):
            TX, HX, PX, s0X, ssX = fams[i]
            for j in range(len(fams)):
                TY, HY, PY, s0Y, ssY = fams[j]
                MXY = eval_M_block(s0X, ssX, w, TY)
                if MXY <= min(HX, HY) + 1e-6:
                    cnt_om += 1
                    vals = np.max((1-ts)[:,None]*PX[None,:] + ts[:,None]*PY[None,:], axis=1)
                    mv = float(vals.min())
                    if mv < best_one_min - 1e-6:
                        best_one_min = mv; wit_om = (PX.copy(), PY.copy(), HX, HY, MXY, float(ts[np.argmin(vals)]), TX, TY, w.copy())
                    MYX = eval_M_block(s0Y, ssY, w, TX)
                    if MYX <= min(HX, HY) + 1e-6:
                        cnt_bm += 1
                        if mv < best_both_min - 1e-6:
                            best_both_min = mv; wit_bm = (PX.copy(), PY.copy(), HX, HY, MXY, MYX, float(ts[np.argmin(vals)]), TX, TY, w.copy())
                        p1_mask = ts <= 0.5
                        v_p1 = float(np.min(np.maximum(ts[p1_mask], vals[p1_mask])))
                        if v_p1 < best_both_p1 - 1e-6:
                            best_both_p1 = v_p1; wit_bp = (PX.copy(), PY.copy(), HX, HY, MXY, MYX)
    print(f"\n[BLOCK-CUBE m={m}] cnt_om={cnt_om}, cnt_bm={cnt_bm}")
    print(f"  M(X,Y)<=min(HX,HY) (ANY t)         : MIN max_p = {best_one_min:.6f}")
    if wit_om and best_one_min < 0.499:
        print(f"    COUNTEREXAMPLE! PX={np.round(wit_om[0],3)}, PY={np.round(wit_om[1],3)}, HX={wit_om[2]:.3f}, HY={wit_om[3]:.3f}, MXY={wit_om[4]:.3f}, t={wit_om[5]:.3f}")
    print(f"  BOTH M(X,Y),M(Y,X)<=min (ANY t)    : MIN max_p = {best_both_min:.6f}")
    if wit_bm and best_both_min < 0.499:
        print(f"    COUNTEREXAMPLE! PX={np.round(wit_bm[0],3)}, PY={np.round(wit_bm[1],3)}, HX={wit_bm[2]:.3f}, HY={wit_bm[3]:.3f}, MXY={wit_bm[4]:.3f}, MYX={wit_bm[5]:.3f}, t={wit_bm[6]:.3f}")
    print(f"  BOTH M(X,Y),M(Y,X)<=min (p1<=0.5)  : MIN max_p = {best_both_p1:.6f}")
