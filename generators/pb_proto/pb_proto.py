"""Bit-exact mirror of lean/UCFormal/PbComp.lean (boundary cells of the pointwise inequalities).

Task kinds:  R (rectangle i<j, i = 0 or j = 43),  D (triangle i = j in (x, d) coordinates),
             B (corner (0,0) blow-up in (t, s)).
Search for split trees (anisotropic bisection); the Lean checker only replays the tree.
"""
import sys, os, math
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pc_proto"))
import int2_proto as P
from int2_proto import add, sub, mul, neg, ONE, ZERO, ONEI, dI, cert, cdiv, LN2, logPt

NZ = 8
gq = P.gq


def qI(n, d=1):
    q = Fr(n, d)
    return ((q.numerator * ONE) // q.denominator, cdiv(q.numerator * ONE, q.denominator))


def lnI(T): return (logPt(T[0])[0], logPt(T[1])[1])


def invI(Y):
    if 0 < Y[0]:
        return ((ONE * ONE) // Y[1], cdiv(ONE * ONE, Y[0]))
    nY = neg(Y)
    return neg(((ONE * ONE) // nY[1], cdiv(ONE * ONE, nY[0])))


def divI(X, Y): return mul(X, invI(Y))


def posT(T):
    return 0 < T[0] and T[1] < ONE and 0 < mul(LN2, mul(T, sub(ONEI, T)))[0]


def hJ(T):
    Om = sub(ONEI, T); Lt = lnI(T); Lo = lnI(Om)
    return (divI(sub(neg(mul(T, Lt)), mul(Om, Lo)), LN2), divI(sub(Lo, Lt), LN2))


HGC = [ZERO] + [hJ(qI(gq[k]))[0] for k in range(1, 44)] + [ZERO]
assert all(HGC[k] == P.HG[k] for k in range(1, 44))
G_I = [qI(q) for q in gq]


class Lin:
    __slots__ = ("c", "a")

    def __init__(s, c=ZERO, a=None):
        s.c = c; s.a = a if a is not None else [ZERO] * NZ

    @staticmethod
    def var(k):
        a = [ZERO] * NZ; a[k] = ONEI; return Lin(ZERO, a)

    def add(s, o): return Lin(add(s.c, o.c), [add(p, q) for p, q in zip(s.a, o.a)])
    def sub(s, o): return Lin(sub(s.c, o.c), [sub(p, q) for p, q in zip(s.a, o.a)])
    def scale(s, k): return Lin(mul(k, s.c), [mul(k, p) for p in s.a])


def cst(c): return Lin(c)


class Quad:
    __slots__ = ("c", "a", "q")

    def __init__(s, c=ZERO, a=None, q=None):
        s.c = c; s.a = a if a is not None else [ZERO] * NZ
        s.q = q if q is not None else [[ZERO] * NZ for _ in range(NZ)]

    @staticmethod
    def of(L): return Quad(L.c, list(L.a))

    @staticmethod
    def prod(A, B):
        R = Quad(mul(A.c, B.c), [add(mul(A.c, B.a[k]), mul(B.c, A.a[k])) for k in range(NZ)])
        for k in range(NZ):
            R.q[k][k] = mul(A.a[k], B.a[k])
            for l in range(k + 1, NZ):
                R.q[k][l] = add(mul(A.a[k], B.a[l]), mul(A.a[l], B.a[k]))
        return R

    def add(s, o):
        return Quad(add(s.c, o.c), [add(p, q) for p, q in zip(s.a, o.a)],
                    [[add(s.q[k][l], o.q[k][l]) for l in range(NZ)] for k in range(NZ)])

    def sub(s, o):
        return Quad(sub(s.c, o.c), [sub(p, q) for p, q in zip(s.a, o.a)],
                    [[sub(s.q[k][l], o.q[k][l]) for l in range(NZ)] for k in range(NZ)])

    def scale(s, k):
        return Quad(mul(k, s.c), [mul(k, p) for p in s.a], [[mul(k, p) for p in r] for r in s.q])

    def copy(s): return Quad(s.c, list(s.a), [list(r) for r in s.q])


def side(c, i, psd, vc, vp, vh):
    spec = i in (32, 33)
    a0 = G_I[i] if spec else HGC[i]
    a1 = G_I[i + 1] if spec else HGC[i + 1]
    W = sub(a1, a0)
    base = Lin.var(vc) if spec else Lin.var(vh)
    if i == 43:
        om = cst(a1).sub(base).scale(invI(W)); tl = cst(ONEI).sub(om)
    else:
        tl = base.sub(cst(a0)).scale(invI(W)); om = cst(ONEI).sub(tl)
    tp = Lin.var(vp) if psd else tl
    omp = cst(ONEI).sub(tp)
    out = {"tl": tl, "om": om, "tp": tp, "omp": omp, "h": Lin.var(vh)}
    for key in ("phi", "w", "v"):
        out[key] = om.scale(dI(c[key][i])).add(tl.scale(dI(c[key][i + 1])))
    return out


K = dict(lam=qI(209, 250), oml=qI(41, 250), pl=qI(19159, 50000), t0=qI(83, 250), dl=qI(3, 10), Hc=qI(21, 25),
         Lf=qI(33083, 50000000), cs=qI(94691, 2000000), gt=qI(152303, 10000000), chi=qI(36061, 2000000),
         half=qI(1, 2))
NAMES = ["Lfl", "cs", "gt", "chi"]


def coeffsB(nm, which, i, j):
    c = cert(NAMES[nm])
    sx = side(c, i, i == 0, 0, 2, 6); sy = side(c, j, j == 0, 1, 3, 7)

    def mat(M):
        E = Quad.prod
        return (E(sx["omp"], sy["omp"]).scale(dI(M[i, j])).add(E(sx["omp"], sy["tp"]).scale(dI(M[i, j + 1])))
                .add(E(sx["tp"], sy["omp"]).scale(dI(M[i + 1, j])))
                .add(E(sx["tp"], sy["tp"]).scale(dI(M[i + 1, j + 1]))))
    Pq = mat(c["P"]); Sq = mat(c["S"])
    X, Y, hs, hr = Lin.var(0), Lin.var(1), Lin.var(4), Lin.var(5)
    hsum = sx["h"].add(sy["h"]).scale(K["half"])
    Qv = (Quad.of(hs.scale(K["lam"])).add(Pq.add(Quad.of(sx["phi"])).add(Quad.of(sy["phi"])).scale(K["oml"]))
          .sub(Quad.of(hsum)).sub(Sq).sub(Quad.prod(cst(K["pl"]).sub(X), sy["w"]))
          .sub(Quad.prod(cst(K["pl"]).sub(Y), sx["w"])))
    if which == 1:
        return Quad.of(hr).sub(Pq).sub(Quad.of(sx["phi"])).sub(Quad.of(sy["phi"]))
    if nm == 0:
        return Qv.add(Quad.of(hsum.scale(K["Lf"])))
    if nm == 1:
        g = Qv.add(Quad.of(hsum.scale(K["Lf"])))
        ch = mul(K["cs"], K["half"])
        if 19 <= i:
            g = g.sub(Quad.prod(X.sub(cst(K["t0"])), sx["h"]).scale(ch))
        if 19 <= j:
            g = g.sub(Quad.prod(Y.sub(cst(K["t0"])), sy["h"]).scale(ch))
        return g
    if nm == 2:
        return (Qv.sub(Quad.of(hsum.scale(K["gt"]))).sub(Quad.prod(cst(K["dl"]).sub(sx["h"]), sy["v"]))
                .sub(Quad.prod(cst(K["dl"]).sub(sy["h"]), sx["v"])))
    return (Qv.add(Quad.of(hsum.scale(K["Lf"]))).sub(Quad.of(hsum.sub(cst(K["Hc"])).scale(K["chi"])))
            .sub(Quad.prod(sx["h"].sub(cst(K["Hc"])), sy["v"])).sub(Quad.prod(sy["h"].sub(cst(K["Hc"])), sx["v"])))


# ------------------------------------------------------------------ slope-form test
def Mq(F, k, l):
    if k == l:
        return add(F.q[k][k], F.q[k][k])
    return F.q[k][l] if k < l else F.q[l][k]


def Fval(F, z):
    t = F.c
    for k in range(NZ):
        t = add(t, mul(F.a[k], z[k]))
        for l in range(k, NZ):
            t = add(t, mul(F.q[k][l], mul(z[k], z[l])))
    return t


def gradK(F, z, k):
    t = F.a[k]
    for l in range(NZ):
        t = add(t, mul(Mq(F, k, l), z[l]))
    return t


def slopeLow(F, Z):
    A = []
    for k in range(NZ):
        D = gradK(F, Z, k)
        if D[0] >= 0:
            A.append((Z[k][0], Z[k][0]))
        elif D[1] <= 0:
            A.append((Z[k][1], Z[k][1]))
        else:
            m = (Z[k][0] + Z[k][1]) // 2; A.append((m, m))
    t = Fval(F, A)
    for k in range(NZ):
        w = Z[:k] + [((A[k][0] + Z[k][0]) // 2, cdiv(A[k][1] + Z[k][1], 2))] + A[k + 1:]
        t = add(t, mul(gradK(F, w, k), sub(Z[k], A[k])))
    return t[0]


# ------------------------------------------------------------------ atoms
P60 = 1 << 60
HTINY = hJ(qI(1, P60))[0][1]


def hPt(q):
    n, d = q.numerator, q.denominator
    if n == 0 or d <= n:
        return ZERO
    if min(n, d - n) * P60 < d:
        return (0, HTINY)
    T = qI(q)
    return hJ(T)[0] if posT(T) else (0, ONE)


def hRange(q0, q1):
    if 2 * q1 <= 1:
        return (hPt(q0)[0], hPt(q1)[1])
    if 2 * q0 >= 1:
        return (hPt(q1)[0], hPt(q0)[1])
    return (min(hPt(q0)[0], hPt(q1)[0]), ONE)


def sOf(x, y): return 1 - (1 - x) * (1 - y)
def rOf(x, y): return Fr(4, 25) * y + Fr(21, 25) * sOf(x, y)


def sqrtI(H, G):
    T = divI(H, G)
    return (math.isqrt(max(T[0], 0) * ONE), math.isqrt(max(T[1], 0) * ONE) + 1)


HG1 = HGC[1]


def atoms4(x0, x1, y0, y1):
    HX = hRange(x0, x1); HY = hRange(y0, y1)
    return [(qI(x0)[0], qI(x1)[1]), (qI(y0)[0], qI(y1)[1]), sqrtI(HX, HG1), sqrtI(HY, HG1),
            hRange(sOf(x0, y0), sOf(x1, y1)), hRange(rOf(x0, y0), rOf(x1, y1)), HX, HY]


# ------------------------------------------------------------------ relaxations
OMTP = (1015497688476288506753187, 1015497688476288506753188)
assert OMTP == qI(21, 25)
IL2 = invI(LN2)
C3I = invI(mul(qI(249, 250), LN2))


def relK(which): return 5 if which == 1 else 4
def k0I(which): return ONEI if which == 2 else OMTP


def linOk(F, k):
    return F.a[k][0] >= 0 and all(F.q[k][l] == ZERO and F.q[l][k] == ZERO for l in range(NZ))


def absOk(F, k):
    return F.a[k] == ZERO and all(F.q[k][l] == ZERO and F.q[l][k] == ZERO for l in range(NZ))


def relaxTan(F, which, D):
    k = relK(which); lam = F.a[k]; R = F.copy(); R.a[k] = ZERO
    c = mul(mul(lam, k0I(which)), D)
    R.a[7] = add(R.a[7], lam); R.a[0] = add(R.a[0], c); R.q[0][1] = add(R.q[0][1], neg(c))
    return R


def relaxChord(F, which, Lam):
    k = relK(which); lam = F.a[k]; R = F.copy(); R.a[k] = ZERO
    lk = mul(lam, k0I(which)); ll = mul(lam, Lam); llk = mul(ll, k0I(which))
    R.c = add(F.c, ll)
    R.a[7] = add(R.a[7], lam); R.q[0][7] = add(R.q[0][7], neg(lk))
    R.a[1] = add(R.a[1], neg(ll)); R.a[0] = add(R.a[0], neg(llk)); R.q[0][1] = add(R.q[0][1], llk)
    return R


def lamLo(c):
    if c == 1:
        return ZERO
    T = qI(c)
    if 0 < T[0]:
        v = mul(neg(lnI(T)), IL2); return (v[0], v[0])
    return ZERO


def cOf(which, x0): return 1 - x0 if which == 2 else 1 - Fr(21, 25) * x0


def candBox(F, which, i, j, rel, x0, x1, y0, y1):
    out = [F]
    q1 = sOf(x1, y1) if which == 2 else rOf(x1, y1)
    if rel and i == 0 and q1 < 1 and posT(qI(q1)):
        d = hJ(qI(q1))[1][0]
        out.append(relaxTan(F, which, (d, d)))
    if rel and j == 43:
        out.append(relaxChord(F, which, lamLo(cOf(which, x0))))
    return out


def relax00(F, which, om):
    k = relK(which); lam = F.a[k]; R = F.copy(); R.a[k] = ZERO
    lk = mul(lam, k0I(which)); lc = mul(lam, C3I)
    R.a[7] = add(R.a[7], lam); R.a[6] = add(R.a[6], lk)
    R.a[0] = add(R.a[0], neg(mul(lk, IL2))); R.a[1] = add(R.a[1], neg(mul(lam, om)))
    R.q[1][6] = add(R.q[1][6], neg(lk)); R.q[0][1] = add(R.q[0][1], mul(lk, IL2))
    R.q[0][0] = add(R.q[0][0], neg(lc)); R.q[0][1] = add(R.q[0][1], neg(lc))
    return R


def omHi(t1):
    u = t1 * t1
    T = qI(u)
    if 0 < T[0]:
        v = mul(T, mul(sub(lnI(qI(u + 1)), lnI(T)), IL2)); return (v[1], v[1])
    return ONEI


DEG = [2, 2, 1, 1, 2, 2, 2, 2]


def powI(S, n):
    r = ONEI
    for _ in range(n):
        r = mul(r, S)
    return r


def scaleC(F, S):
    Q = Quad()
    for k in range(NZ):
        Q.a[k] = F.a[k] if DEG[k] == 2 else ZERO
        for l in range(NZ):
            Q.q[k][l] = mul(F.q[k][l], powI(S, DEG[k] + DEG[l] - 2))
    return Q


G1I = G_I[1]


def zbox(T):
    T2 = mul(T, T)
    return [(0, mul(G1I, T2)[1]), (0, G1I[1]), T, ONEI, ZERO, ZERO, mul(HG1, T2), HG1]


# ------------------------------------------------------------------ box tests and trees
def segI(a, b): return (qI(a)[0], qI(b)[1])


def make_test(kind, nm, which, i, j):
    """(pre_ok, test(box) -> margin, >= 0 passes)"""
    if kind == "B":
        F = coeffsB(nm, which, 0, 0); k = relK(which)
        pre = F.c[0] >= 0 and F.a[2][0] >= 0 and F.a[3][0] >= 0 and linOk(F, k) and absOk(F, 9 - k)

        def test(b):
            t0, t1, s0, s1 = b
            return slopeLow(scaleC(relax00(F, which, omHi(t1)), segI(s0, s1)), zbox(segI(t0, t1)))
        return pre, test
    F = coeffsB(nm, which, i, j); rel = linOk(F, relK(which))
    cap = gq[i + 1]

    def test(b):
        if kind == "D":
            x0, x1, d0, d1 = b
            if cap < x0 + d0:
                return 1
            y0 = x0 + d0; y1 = min(x1 + d1, cap)
        else:
            x0, x1, y0, y1 = b
        Z = atoms4(x0, x1, y0, y1)
        return max(slopeLow(G, Z) for G in candBox(F, which, i, j, rel, x0, x1, y0, y1))
    return True, test


def root(kind, i, j):
    if kind == "B":
        return (Fr(0), Fr(1), Fr(0), Fr(1))
    if kind == "D":
        return (gq[i], gq[i + 1], Fr(0), gq[i + 1] - gq[i])
    return (gq[i], gq[i + 1], gq[j], gq[j + 1])


def search(kind, nm, which, i, j, maxd=60, budget=60000):
    """tree = 'L' | ('x', a, b) | ('y', a, b)"""
    pre, test = make_test(kind, nm, which, i, j)
    if not pre:
        raise RuntimeError("precondition")
    cnt = [0]

    def rec(b, d, val=None):
        cnt[0] += 1
        if cnt[0] > budget:
            raise RuntimeError("budget")
        v = test(b) if val is None else val
        if v >= 0:
            return 'L'
        if d >= maxd:
            raise RuntimeError(f"depth at {[float(t) for t in b]}")
        x0, x1, y0, y1 = b; xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        bx = [(x0, xm, y0, y1), (xm, x1, y0, y1)]; by = [(x0, x1, y0, ym), (x0, x1, ym, y1)]
        cx = [test(t) for t in bx]; cy = [test(t) for t in by]
        px = sum(c >= 0 for c in cx); py = sum(c >= 0 for c in cy)
        if (px, min(cx)) >= (py, min(cy)):
            return ('x', rec(bx[0], d + 1, cx[0]), rec(bx[1], d + 1, cx[1]))
        return ('y', rec(by[0], d + 1, cy[0]), rec(by[1], d + 1, cy[1]))
    return rec(root(kind, i, j), 0)


def leaves(t): return 1 if t == 'L' else leaves(t[1]) + leaves(t[2])


def replay(kind, nm, which, i, j, t):
    pre, test = make_test(kind, nm, which, i, j)

    def rec(t, b):
        if t == 'L':
            return test(b) >= 0
        x0, x1, y0, y1 = b; xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        if t[0] == 'x':
            return rec(t[1], (x0, xm, y0, y1)) and rec(t[2], (xm, x1, y0, y1))
        return rec(t[1], (x0, x1, y0, ym)) and rec(t[2], (x0, x1, ym, y1))
    return pre and rec(t, root(kind, i, j))


def lean_tree(t):
    if t == 'L':
        return ".leaf"
    return f"(.s{t[0]} {lean_tree(t[1])} {lean_tree(t[2])})"


if __name__ == "__main__":
    import time
    for a in sys.argv[1:]:
        kind, nm, w, i, j = a.split(":"); nm, w, i, j = int(nm), int(w), int(i), int(j)
        t0 = time.time(); t = search(kind, nm, w, i, j)
        print(a, "leaves", leaves(t), f"{time.time()-t0:.1f}s", lean_tree(t)[:160], flush=True)
