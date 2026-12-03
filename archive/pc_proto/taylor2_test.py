"""Compare box counts: stage-5 first-order centred form vs a second-order Taylor bound
   G(box) >= G(m) - |Gx(m)| rx - |Gy(m)| ry - 1/2 (|Hxx| rx^2 + 2 |Hxy| rx ry + |Hyy| ry^2)   (Hessian over the box).
Usage: python taylor2_test.py cs 2 24 24 [budget]"""
import sys, os, time, importlib.util
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("s5", os.path.join(ROOT, "arb_stage5_pointwise.py"))
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
from flint import arb
ONE = S.ONE; Z = arb(0)


class D2:
    """second-order dual number in two variables (a, b)"""
    __slots__ = ("v", "a", "b", "aa", "ab", "bb")

    def __init__(s, v, a=Z, b=Z, aa=Z, ab=Z, bb=Z):
        s.v, s.a, s.b, s.aa, s.ab, s.bb = v, a, b, aa, ab, bb

    def __add__(s, o):
        if isinstance(o, D2):
            return D2(s.v + o.v, s.a + o.a, s.b + o.b, s.aa + o.aa, s.ab + o.ab, s.bb + o.bb)
        return D2(s.v + o, s.a, s.b, s.aa, s.ab, s.bb)
    __radd__ = __add__

    def __neg__(s):
        return D2(-s.v, -s.a, -s.b, -s.aa, -s.ab, -s.bb)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if isinstance(o, D2):
            return D2(s.v * o.v, s.a * o.v + s.v * o.a, s.b * o.v + s.v * o.b,
                      s.aa * o.v + 2 * s.a * o.a + s.v * o.aa,
                      s.ab * o.v + s.a * o.b + s.b * o.a + s.v * o.ab,
                      s.bb * o.v + 2 * s.b * o.b + s.v * o.bb)
        return D2(s.v * o, s.a * o, s.b * o, s.aa * o, s.ab * o, s.bb * o)
    __rmul__ = __mul__

    def __truediv__(s, o):
        return s * (ONE / o)

    def log(s):
        i1 = ONE / s.v; i2 = -i1 * i1
        return D2(s.v.log(), s.a * i1, s.b * i1, s.aa * i1 + s.a * s.a * i2,
                  s.ab * i1 + s.a * s.b * i2, s.bb * i1 + s.b * s.b * i2)


def run(task, method, budget):
    name, which, i, j = task
    diag = i == j
    gi, gi1 = S.G_ARB[i], S.G_ARB[i + 1]; gj, gj1 = S.G_ARB[j], S.G_ARB[j + 1]
    Wx = gi1 - gi; Wy = Wx if diag else gj1 - gj
    stack = [(0, 0, 0)]; nbox = 0; und = 0
    while stack:
        L, a, b = stack.pop(); nbox += 1
        if nbox > budget:
            return nbox, "budget"
        sc = arb(1) / arb(2 ** L)
        x0 = gi + Wx * arb(a) * sc; x1 = gi + Wx * arb(a + 1) * sc
        if diag:
            d0 = Wx * arb(b) * sc; d1 = Wx * arb(b + 1) * sc
            if x0 + d0 > gi1:
                continue
            # a box crossing y = g_{i+1}: the cell-i formula is evaluated on the whole box (smooth extension)
            mx = (x0 + x1) / 2; md = (d0 + d1) / 2; rx = (x1 - x0) / 2; ry = (d1 - d0) / 2
            Xb = x0.union(x1); Db = d0.union(d1)
            mk = lambda X, Dd, cls: (cls(X, ONE, Z), cls(X + Dd, ONE, ONE))
        else:
            y0 = gj + Wy * arb(b) * sc; y1 = gj + Wy * arb(b + 1) * sc
            mx = (x0 + x1) / 2; md = (y0 + y1) / 2; rx = (x1 - x0) / 2; ry = (y1 - y0) / 2
            Xb = x0.union(x1); Db = y0.union(y1)
            mk = lambda X, Yy, cls: (cls(X, ONE, Z), cls(Yy, Z, ONE))
        try:
            if method == 1:
                Xd, Yd = mk(Xb, Db, S.D)
                Gb = S.G_value(name, which, Xd, i, Yd, j, True)
                Gm = S.G_value(name, which, mx, i, (mx + md) if diag else md, j, False)
                lo = Gm.lower() - Gb.a.abs_upper() * rx - Gb.b.abs_upper() * ry
            else:
                Xd, Yd = mk(mx, md, S.D)
                Gm = S.G_value(name, which, Xd, i, Yd, j, True)
                Xh, Yh = mk(Xb, Db, D2)
                H = S.G_value(name, which, Xh, i, Yh, j, True)
                lo = (Gm.v.lower() - Gm.a.abs_upper() * rx - Gm.b.abs_upper() * ry
                      - (H.aa.abs_upper() * rx * rx + 2 * H.ab.abs_upper() * rx * ry + H.bb.abs_upper() * ry * ry) / 2)
            ok = lo >= 0
        except Exception:
            ok = False
        if ok:
            continue
        if L >= 40:
            und += 1; continue
        for da in (0, 1):
            for db in (0, 1):
                stack.append((L + 1, 2 * a + da, 2 * b + db))
    return nbox, und


if __name__ == "__main__":
    task = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    budget = int(sys.argv[5]) if len(sys.argv) > 5 else 3_000_000
    for m in (2, 1):
        t = time.time(); r = run(task, m, budget)
        print(task, "method", m, "boxes", r, f"{time.time()-t:.0f}s", flush=True)
