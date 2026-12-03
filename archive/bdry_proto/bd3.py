"""strips with per-box relaxations:
   tangent (x-cell 0, s1<1):  h(s) >= h(y) + x(1-y) D,  D <= h'(s1);   h(r) >= h(y) + (1-th) x (1-y) D_r
   chord+  (y-cell 43):       h(s) >= (1-x)h(y) + Lam (1-x)(1-y),  Lam <= log2(1/(1-x0));  r: k0=(1-th)"""
import sys, time
from bd_proto import *
import int2_proto as P2
L2 = P2.lnI(qI(Fr(2))); IL2 = inv(L2)

def base(F, which):
    k = HR if which == 1 else HS
    lam = F.a[k]
    R = Quad(F.c, list(F.a), [list(r) for r in F.q]); R.a[k] = ZERO
    k0 = ONEI if which == 2 else P.omth
    return R, lam, k0

def relax_tan(F, which, D):
    R, lam, k0 = base(F, which)
    R.a[HY] = add(R.a[HY], lam)
    c = mul(mul(lam, k0), D)
    R.a[X_] = add(R.a[X_], c); R.q[X_][Y_] = sub(R.q[X_][Y_], c)
    return R

def relax_chord(F, which, Lam):
    R, lam, k0 = base(F, which)
    lk = mul(lam, k0); ll = mul(lam, Lam); llk = mul(ll, k0)
    R.c = add(R.c, ll)
    R.a[HY] = add(R.a[HY], lam); R.q[X_][HY] = sub(R.q[X_][HY], lk)
    R.a[Y_] = sub(R.a[Y_], ll); R.a[X_] = sub(R.a[X_], llk); R.q[X_][Y_] = add(R.q[X_][Y_], llk)
    return R

def dh_lo(q):  # lower bound of h'(q) = log2((1-q)/q), 0<q<1
    return (HJ(qI(q), need_d=True).d1[0], HJ(qI(q), need_d=True).d1[0])

def lam_lo(c0):  # lower bound of log2(1/c0), c0 = 1 - k0 x0 in (0,1]
    if c0 == 1: return ZERO
    v = mul(neg(P2.lnI(qI(c0))), IL2); return (v[0], v[0])

def cands(F, which, i, j, x0, x1, y0, y1):
    out = [F]
    k0 = 1 if which == 2 else Fr(21, 25)
    if i == 0 and y1 < 1:
        s1 = 1 - (1 - x1) * (1 - y1)
        q1 = s1 if which == 2 else Fr(4, 25) * y1 + Fr(21, 25) * s1
        out.append(relax_tan(F, which, dh_lo(q1)))
    if j == 43:
        out.append(relax_chord(F, which, lam_lo(1 - k0 * x0)))
    return out

def atoms_d(i, x0, x1, d0, d1):
    y0 = x0 + d0; y1 = min(x1 + d1, gq[i + 1]); return (x0, x1, y0, y1)

def run(task, maxd=90, budget=100000):
    name, w, i, j = task
    F = coeffs(name, w, i, j)
    diag = i == j
    W = gq[i + 1] - gq[i]
    def test(b):
        if diag:
            x0, x1, d0, d1 = b
            if x0 + d0 > gq[i + 1]: return 1
            bb = atoms_d(i, *b)
        else: bb = b
        Z = atoms(i, j, *bb)
        return max(box_lower(G, Z) for G in cands(F, w, i, j, *bb))
    root = (gq[i], gq[i + 1], Fr(0), W) if diag else (gq[i], gq[i + 1], gq[j], gq[j + 1])
    st = [(root, 0)]; n = 0; fails = []; md = 0
    while st:
        b, d = st.pop(); n += 1; md = max(md, d)
        if n > budget: return n, ["budget"], md
        if test(b) >= 0: continue
        if d >= maxd: fails.append(tuple(float(t) for t in b)); continue
        x0, x1, y0, y1 = b; xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        cx = [test((x0, xm, y0, y1)), test((xm, x1, y0, y1))]
        cy = [test((x0, x1, y0, ym)), test((x0, x1, ym, y1))]
        px = sum(c >= 0 for c in cx); py = sum(c >= 0 for c in cy)
        if (px, min(cx)) >= (py, min(cy)): st += [((x0, xm, y0, y1), d + 1), ((xm, x1, y0, y1), d + 1)]
        else: st += [((x0, x1, y0, ym), d + 1), ((x0, x1, ym, y1), d + 1)]
    return n, fails, md

if __name__ == "__main__":
    for t in sys.argv[1:]:
        t = tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":")))
        t0 = time.time(); n, f, md = run(t)
        print(t, "boxes", n, "depth", md, "fails", len(f), f[:2], f"{time.time()-t0:.1f}s", flush=True)
