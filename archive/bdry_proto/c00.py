"""corner (0,0): x<=y<=g1.  Relaxation  h(s|r) >= h(y) + kap h(x) - y - kap x - kap x y/((1-2g1) ln2)  (kap_s = 1-g1, kap_r=(1-th)(1-g1)),
then hx = hg1 tx^2, x = rho_x hx (0<=rho<=g1/h(g1)),  tx = t s, ty = s;  psi = F/s^2.  Float scan of min psi."""
import numpy as np, math
from bd_proto import *
def f(I): return (I[0]+I[1])/2/ONE
g1 = 1/500; hg1 = f(HG[1]); L2 = math.log(2); th = 0.16
rm = g1/hg1
def F_float(F):
    c = f(F.c); a = [f(v) for v in F.a]; q = [[f(v) for v in r] for r in F.q]
    return c, a, q
def ev(cq, z):
    c, a, q = cq; t = c
    for k in range(8):
        t += a[k]*z[k]
        for l in range(k, 8): t += q[k][l]*z[k]*z[l]
    return t
for nm in ["Lfl","cs","gt","chi"]:
    for w in (1,2):
        F = coeffs(nm, w, 0, 0); cq = F_float(F)
        k = HR if w == 1 else HS; lam = cq[1][k]; cq[1][k] = 0
        kap = (1-th)*(1-g1) if w == 1 else 1-g1
        worst = 1e9
        for t in np.linspace(0,1,101):
            for s in np.linspace(1e-4,1,60):
                for rx in (0, rm):
                    for ry in (0, rm):
                        tx, ty = t*s, s; hx = hg1*tx*tx; hy = hg1*ty*ty; x = rx*hx; y = ry*hy
                        if x > y: continue
                        L = hy + kap*hx - y - kap*x - kap*x*y/((1-2*g1)*L2)
                        z = [x, y, tx, ty, 0, 0, hx, hy]
                        val = (ev(cq, z) + lam*L)/(s*s)
                        if val < worst: worst, at = val, (t, s, rx, ry)
        print(nm, w, "min psi %.3e" % worst, "at", tuple(round(v,4) for v in at))
