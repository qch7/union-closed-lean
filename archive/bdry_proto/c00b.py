"""corner (0,0), x<=y<=g1, integer prototype.
Relaxation (tangent / KL >= 0):  h(y+b) >= hy + k0(1-y)(hx - x/ln2) - c3 x(x+y) - y*om(q),
   b = k0 x(1-y) (k0 = 1 for s, 1-th for r),  c3 = 1/((1-2g1) ln2),  q = x/y <= t^2,  om(q) = q log2(1+1/q) <= om(t1^2).
Blow-up  tau_x = t s, tau_y = s;  z = D(s) z',  d = (2,2,1,1,2,2,2,2):
   z' = (x' in [0,g1 t^2], y' in [0,g1], t, 1, 0, 0, hg1 t^2, hg1).
Q(z) >= s^2 Q'_s(z')  after dropping c, a_px, a_py (must be >= 0)."""
import sys, time
from bd_proto import *

import int2_proto as P2

DEG = [2, 2, 1, 1, 2, 2, 2, 2]
g1 = gq[1]; G1 = qI(g1); HG1 = HG[1]
L2 = P2.lnI(qI(Fr(2)))
C3 = inv(mul(qI(1 - 2 * g1), L2))
IL2 = inv(L2)

def om_hi(t1):
    """upper bound of t1^2 log2(1 + 1/t1^2)"""
    if t1 == 0: return ZERO
    u = t1 * t1
    v = mul(qI(u), mul(sub(P2.lnI(qI(u + 1)), P2.lnI(qI(u))), IL2))
    return (v[1], v[1])

def relax00(F, which, omI):
    k = HR if which == 1 else HS
    lam = F.a[k]
    R = Quad(F.c, list(F.a), [list(r) for r in F.q]); R.a[k] = ZERO
    k0 = ONEI if which == 2 else P.omth
    lk = mul(lam, k0)
    # + lam*hy
    R.a[HY] = add(R.a[HY], lam)
    # + lam k0 (1-y)(hx - x/ln2) = lk hx - lk/ln2 x - lk y hx + lk/ln2 x y
    R.a[HX] = add(R.a[HX], lk)
    R.a[X_] = sub(R.a[X_], mul(lk, IL2))
    R.q[Y_][HX] = sub(R.q[Y_][HX], lk)
    R.q[X_][Y_] = add(R.q[X_][Y_], mul(lk, IL2))
    # - lam c3 (x^2 + x y)
    lc = mul(lam, C3)
    R.q[X_][X_] = sub(R.q[X_][X_], lc)
    R.q[X_][Y_] = sub(R.q[X_][Y_], lc)
    # - lam om y
    R.a[Y_] = sub(R.a[Y_], mul(lam, omI))
    return R

def pw(S, e):
    r = ONEI
    for _ in range(e): r = mul(r, S)
    return r

def scaled(R, S):
    """Q'_s: coefficients for z' (c, a_px, a_py dropped; checked >= 0 separately)"""
    Q = Quad(ZERO, [ZERO] * NZ, [[ZERO] * NZ for _ in range(NZ)])
    for k in range(NZ):
        if DEG[k] == 2: Q.a[k] = R.a[k]
        for l in range(k, NZ):
            Q.q[k][l] = mul(R.q[k][l], pw(S, DEG[k] + DEG[l] - 2))
    return Q

def zbox(t0, t1):
    T = (qI(t0)[0], qI(t1)[1]); T2 = mul(T, T)
    return [(0, mul(G1, T2)[1]), (0, G1[1]), T, ONEI, ZERO, ZERO, mul(HG1, T2), HG1]

def run(name, which, maxd=40):
    F = coeffs(name, which, 0, 0)
    low = [F.c, F.a[PX], F.a[PY]]
    lowok = all(v[0] >= 0 for v in low)
    st = [((Fr(0), Fr(1), Fr(0), Fr(1)), 0)]; n = 0; fails = []
    def test(b):
        t0, t1, s0, s1 = b
        R = relax00(F, which, om_hi(t1))
        S = (qI(s0)[0], qI(s1)[1])
        return box_lower(scaled(R, S), zbox(t0, t1))
    while st:
        b, d = st.pop(); n += 1
        if test(b) >= 0: continue
        if d >= maxd: fails.append(tuple(float(v) for v in b)); continue
        t0, t1, s0, s1 = b; tm = (t0 + t1) / 2; sm = (s0 + s1) / 2
        ct = [test((t0, tm, s0, s1)), test((tm, t1, s0, s1))]
        cs = [test((t0, t1, s0, sm)), test((t0, t1, sm, s1))]
        pt = sum(c >= 0 for c in ct); ps = sum(c >= 0 for c in cs)
        if (pt, min(ct)) >= (ps, min(cs)): st += [((t0, tm, s0, s1), d + 1), ((tm, t1, s0, s1), d + 1)]
        else: st += [((t0, t1, s0, sm), d + 1), ((t0, t1, sm, s1), d + 1)]
    return lowok, [tuple(v) for v in low], n, fails

if __name__ == "__main__":
    for name in ["Lfl", "cs", "gt", "chi"]:
        for w in (1, 2):
            t = time.time(); lo, low, n, f = run(name, w)
            print(name, w, "low>=0", lo, low, "boxes", n, "fails", len(f), f[:2], f"{time.time()-t:.1f}s", flush=True)
