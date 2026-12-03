import numpy as np
from scipy import sparse
import clarabel

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, -(xc*np.log2(xc) + (1-xc)*np.log2(1-xc)))

def eval_basis_pair(x, g, lin_lo=0.46, lin_hi=0.54, sqrt_ends=True):
    """
    Returns (E_lin, E_psd):
    - E_lin: piecewise-h partition of unity (linear in h(x) on [0, lin_lo] and [lin_hi, 1], linear in x on [lin_lo, lin_hi])
    - E_psd: same on interior, EXCEPT on [g[0]=0, g[1]] uses sqrt(h(x)/h(g[1])) and on [g[-2], g[-1]=1] uses sqrt(h(x)/h(g[-2]))!
    """
    x = np.asarray(x, dtype=np.float64)
    K = len(g)
    hg = h(g); hx = h(x)
    idx = np.clip(np.searchsorted(g, x, side='right') - 1, 0, K - 2)
    g0 = g[idx]; g1 = g[idx + 1]
    h0 = hg[idx]; h1 = hg[idx + 1]
    use_h = (g1 <= lin_lo + 1e-12) | (g0 >= lin_hi - 1e-12)
    dh = np.where(use_h, h1 - h0, 1.0)
    t_h = np.where(use_h, (hx - h0) / dh, 0.0)
    t_x = (x - g0) / (g1 - g0)
    t_lin = np.clip(np.where(use_h, t_h, t_x), 0.0, 1.0)

    t_psd = t_lin.copy()
    if sqrt_ends:
        # On interval 0: [0, g[1]], t_lin = h(x)/h(g[1]) -> t_psd = sqrt(t_lin)
        m0 = (idx == 0)
        t_psd[m0] = np.sqrt(t_lin[m0])
        # On last interval K-2: [g[-2], 1], 1 - t_lin = h(x)/h(g[-2]) -> 1 - t_psd = sqrt(1 - t_lin)
        m1 = (idx == K - 2)
        t_psd[m1] = 1.0 - np.sqrt(1.0 - t_lin[m1])

    ar = np.arange(len(x))
    E_lin = np.zeros((len(x), K), dtype=np.float64)
    E_lin[ar, idx] = 1.0 - t_lin; E_lin[ar, idx + 1] = t_lin
    E_psd = np.zeros((len(x), K), dtype=np.float64)
    E_psd[ar, idx] = 1.0 - t_psd; E_psd[ar, idx + 1] = t_psd
    return E_lin, E_psd

g = np.unique(np.concatenate([
    [0.0, 0.002, 0.01, 0.03, 0.06, 0.09, 0.115, 0.145, 0.18, 0.22, 0.26],
    np.linspace(0.28, 0.40, 19),
    [0.43, 0.46, 0.50, 0.54, 0.60, 0.68, 0.76, 0.84, 0.90, 0.95, 0.98, 0.995, 0.999, 1.0]
]))
K = len(g)
lam, th, t0, p_lim = 0.836, 0.160, 0.332, 0.383190
hx = h(g); X = g[:,None]; Y = g[None,:]
R0 = h(X + Y - X*Y); Rth = h(th*np.maximum(X,Y) + (1-th)*(X+Y-X*Y))
idx = {}; k = 0
for j in range(K):
    for i in range(j+1): idx[(i,j)] = k; k += 1
m = k; s2 = np.sqrt(2.0)

# Solve standard KxK Clarabel (fast, ~0.8s!)
off_P = 0; off_S = m; off_phi = 2*m; off_w = off_phi + K; off_z = off_w + K; nvar = off_z + 1
q = np.zeros(nvar); q[off_z] = 1.0
rows=[]; cols=[]; vals=[]; b_list=[]; r=0; cones=[]
for j in range(K):
    for i in range(j+1):
        sc = 1.0 if i==j else 1.0/s2
        rows.append(r); cols.append(off_P+idx[(i,j)]); vals.append(sc)
        if i==j: rows.append(r); cols.append(off_phi+i); vals.append(2.0)
        else:
            rows.append(r); cols.append(off_phi+i); vals.append(1.0)
            rows.append(r); cols.append(off_phi+j); vals.append(1.0)
        b_list.append(float(Rth[i,j])); r += 1
cones.append(clarabel.NonnegativeConeT(m))
for j in range(K):
    for i in range(j+1):
        sc = 1.0 if i==j else 1.0/s2
        rows.append(r); cols.append(off_P+idx[(i,j)]); vals.append(-(1-lam)*sc)
        rows.append(r); cols.append(off_S+idx[(i,j)]); vals.append(sc)
        if i==j:
            rows.append(r); cols.append(off_phi+i); vals.append(-2*(1-lam))
            rows.append(r); cols.append(off_w+i); vals.append(2*(p_lim-g[i]))
        else:
            rows.append(r); cols.append(off_phi+i); vals.append(-(1-lam))
            rows.append(r); cols.append(off_phi+j); vals.append(-(1-lam))
            rows.append(r); cols.append(off_w+j); vals.append(p_lim-g[i])
            rows.append(r); cols.append(off_w+i); vals.append(p_lim-g[j])
        havg = 0.5*(hx[i]+hx[j])
        if havg > 0: rows.append(r); cols.append(off_z); vals.append(-havg)
        b_list.append(float(lam*R0[i,j] - havg)); r += 1
cones.append(clarabel.NonnegativeConeT(m))
for i in range(K):
    rows.append(r); cols.append(off_w+i); vals.append(-1.0); b_list.append(0.0); r += 1
cones.append(clarabel.NonnegativeConeT(K))
for k_ in range(m): rows.append(r); cols.append(off_P+k_); vals.append(-1.0); b_list.append(0.0); r += 1
cones.append(clarabel.PSDTriangleConeT(K))
for k_ in range(m): rows.append(r); cols.append(off_S+k_); vals.append(-1.0); b_list.append(0.0); r += 1
cones.append(clarabel.PSDTriangleConeT(K))
st = clarabel.DefaultSettings(); st.verbose = False
st.tol_gap_abs = 1e-10; st.tol_gap_rel = 1e-10; st.tol_feas = 1e-10
sol = clarabel.DefaultSolver(sparse.csc_matrix((nvar,nvar)), q, sparse.csc_matrix((vals,(rows,cols)), shape=(r,nvar)), np.array(b_list), cones, st).solve()
z = float(sol.x[off_z])
P = np.zeros((K,K)); S = np.zeros((K,K))
for j in range(K):
    for i in range(j+1):
        sc = 1.0 if i==j else 1.0/s2
        P[i,j] = P[j,i] = sol.x[off_P+idx[(i,j)]]*sc
        S[i,j] = S[j,i] = sol.x[off_S+idx[(i,j)]]*sc
phi = np.array(sol.x[off_phi:off_phi+K]); w = np.maximum(sol.x[off_w:off_w+K], 0.0)
# Gauge-fix P, phi so P[0,:]=0 and phi[0]=0! (EXACT identity on grid nodes!)
P0 = P[:, 0].copy(); P00 = P[0, 0]
P_g = P - P0[:, None] - P0[None, :] + P00
phi_g = phi + P0 - 0.5 * P00
evP, VP = np.linalg.eigh(P_g); P_psd = (VP * np.maximum(evP, 0.0)) @ VP.T
evS, VS = np.linalg.eigh(S); S_psd = (VS * np.maximum(evS, 0.0)) @ VS.T

pts = np.unique(np.concatenate([
    [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3],
    np.linspace(0.0, 1.0, 400),
    1.0 - np.array([1e-3, 5e-4, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12]),
    g
]))
for sqrt_ends in [False, True]:
    E_lin, E_psd = eval_basis_pair(pts, g, sqrt_ends=sqrt_ends)
    P_xy = E_psd @ P_psd @ E_psd.T
    S_xy = E_psd @ S_psd @ E_psd.T
    phi_x = E_lin @ phi_g
    w_x = E_lin @ w
    h_p = h(pts); Xp = pts[:,None]; Yp = pts[None,:]
    R0p = h(Xp + Yp - Xp*Yp); Rthp = h(th*np.maximum(Xp,Yp) + (1-th)*(Xp+Yp-Xp*Yp))
    G1 = Rthp - P_xy - phi_x[:,None] - phi_x[None,:]
    G2 = lam*R0p + (1-lam)*(P_xy + phi_x[:,None] + phi_x[None,:]) - 0.5*(1-z)*(h_p[:,None]+h_p[None,:]) - S_xy - ((p_lim-Xp)*w_x[None,:] + (p_lim-Yp)*w_x[:,None])
    i1 = np.unravel_index(np.argmin(G1), G1.shape)
    i2 = np.unravel_index(np.argmin(G2), G2.shape)
    print(f'sqrt_ends={str(sqrt_ends):5s} | z={z:.7f} | min G1={G1[i1]:+.3e}@({pts[i1[0]]:.5g},{pts[i1[1]]:.5g}) | min G2={G2[i2]:+.3e}@({pts[i2[0]]:.5g},{pts[i2[1]]:.5g})')
