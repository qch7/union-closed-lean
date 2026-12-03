"""Arb rigorous verification of the 8 pointwise inequalities G1_r >= 0, G2_r >= 0 on [0,1]^2 (Blueprint 2.2).

Definitions are taken from the Blueprint (exact rational parameters, exact rational grid nodes, exact dyadic matrices
from the npz).  All functions are symmetric in (x,y), so only x <= y is verified.

Partition:  cells [g_i,g_{i+1}] (44 of them).  On a cell pair (i,j), i<j, every function is smooth in (x,y).
On a diagonal cell i=j we use the triangle x<=y in coordinates (x, d=y-x) so max(x,y)=y.
Certification of a box:
  (a) centred form  G(box) subset G(m) + grad G(box) . (p-m)   with forward-mode AD in ball arithmetic;
  (b) fallback "naive" enclosure with exact unimodal ranges for h on every ball (valid on boxes touching 0 or 1).
A box is accepted iff the enclosure's lower endpoint is >= 0; otherwise it is bisected.  Boxes still undecided at the
maximum depth are RECORDED (not hidden): they are exactly the places that need separate analytic treatment.
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import sys, time, math, itertools, os
from fractions import Fraction as Fr
import numpy as np
from flint import arb, ctx

ctx.prec = 128
NPZ = np.load(CERTS)


def Q(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


# ---- exact parameters ---------------------------------------------------------------------------
_LAM = Fr(os.environ.get("UC_LAM", "209/250"))
lam = Q(_LAM); oml = Q(1 - _LAM); th = Q(Fr(4, 25)); omth = Q(1 - Fr(4, 25))
pl = Q(Fr(19159, 50000)); t0 = Q(Fr(83, 250)); dl = Q(Fr(3, 10)); Hc = Q(Fr(21, 25))
Lf = Q(Fr(33083, 50_000_000)) * Q(Fr(os.environ.get("UC_LF_SCALE", "1"))); cs_ = Q(Fr(94691, 2_000_000)); gt_ = Q(Fr(152303, 10_000_000)); chi_ = Q(Fr(36061, 2_000_000))
ONE = arb(1); LN2 = arb(2).log()
gq = [Fr(str(round(float(v), 6))) for v in NPZ["g"]]
assert all(abs(float(q) - float(v)) < 1e-15 for q, v in zip(gq, NPZ["g"]))
G_ARB = [Q(q) for q in gq]
K = len(gq)


# ---- forward-mode dual numbers over arb (value, d/da, d/db) --------------------------------------
class D:
    __slots__ = ("v", "a", "b")

    def __init__(s, v, a, b):
        s.v, s.a, s.b = v, a, b

    def __add__(s, o):
        if type(o).__name__ == "Ly":
            return NotImplemented
        return D(s.v + o.v, s.a + o.a, s.b + o.b) if isinstance(o, D) else D(s.v + o, s.a, s.b)
    __radd__ = __add__

    def __sub__(s, o):
        if type(o).__name__ == "Ly":
            return NotImplemented
        return D(s.v - o.v, s.a - o.a, s.b - o.b) if isinstance(o, D) else D(s.v - o, s.a, s.b)

    def __rsub__(s, o):
        return D(o - s.v, -s.a, -s.b)

    def __neg__(s):
        return D(-s.v, -s.a, -s.b)

    def __mul__(s, o):
        if type(o).__name__ == "Ly":
            return NotImplemented
        if isinstance(o, D):
            return D(s.v * o.v, s.a * o.v + s.v * o.a, s.b * o.v + s.v * o.b)
        return D(s.v * o, s.a * o, s.b * o)
    __rmul__ = __mul__

    def __truediv__(s, o):
        return D(s.v / o, s.a / o, s.b / o)       # o is a plain arb constant

    def log(s):
        inv = ONE / s.v
        return D(s.v.log(), s.a * inv, s.b * inv)

    def sqrt(s):
        r = s.v.sqrt(); f = ONE / (2 * r)
        return D(r, s.a * f, s.b * f)


class Ly:
    """Formal linear form  sum_k coef_k * f_k(v)  in the y-side singular basis near y = 1 (v = 1-y):
       'c' : 1,  'H' : h(v),  'v' : v,  'vH' : v*h(v),  'K' : h(kappa(x) v),  'U' : h((1-x) v).
       Coefficients are arb or D (functions of x only)."""
    __slots__ = ("c",)

    def __init__(s, c):
        s.c = c

    def _comb(s, o, sign):
        d = dict(s.c)
        for k, v in o.c.items():
            vv = v if sign > 0 else -v
            d[k] = vv if k not in d else d[k] + vv
        return Ly(d)

    def __add__(s, o):
        if isinstance(o, Ly):
            return s._comb(o, 1)
        d = dict(s.c); d["c"] = o if "c" not in d else d["c"] + o
        return Ly(d)
    __radd__ = __add__

    def __sub__(s, o):
        if isinstance(o, Ly):
            return s._comb(o, -1)
        d = dict(s.c); d["c"] = (-o) if "c" not in d else d["c"] - o
        return Ly(d)

    def __rsub__(s, o):
        d = {k: -v for k, v in s.c.items()}
        d["c"] = o if "c" not in d else d["c"] + o
        return Ly(d)

    def __neg__(s):
        return Ly({k: -v for k, v in s.c.items()})

    def __mul__(s, o):
        return Ly({k: v * o for k, v in s.c.items()})
    __rmul__ = __mul__

    def __truediv__(s, o):
        return Ly({k: v / o for k, v in s.c.items()})


def h_exact_pt(a):
    """h at a point ball in [0,1], exact 0 at the endpoints"""
    if a <= 0 or a >= 1:
        return arb(0)
    return -(a * a.log() + (ONE - a) * (ONE - a).log()) / LN2


def hI(X):
    """exact range enclosure of h over the ball X (h unimodal, max 1 at 1/2); clamps X to [0,1]."""
    lo = X.lower(); hi = X.upper()
    if lo < 0: lo = arb(0)
    if hi > 1: hi = arb(1)
    out = h_exact_pt(lo).union(h_exact_pt(hi))
    if lo <= Q(Fr(1, 2)) and hi >= Q(Fr(1, 2)):
        out = out.union(arb(1))
    return out


def hI_pair(t, om):
    return hI(t) if t.mid() <= 0.5 else hI(om)


def hD(t, om):
    return -(t * t.log() + om * om.log()) / LN2


HG = [h_exact_pt(g) for g in G_ARB]
PHI_SCALE = Q(Fr(os.environ.get("UC_PHI_SCALE", "1")))        # negative-control hooks only (default exactly 1)
P_SCALE = Q(Fr(os.environ.get("UC_P_SCALE", "1")))

CERT = {}


def cert(name):
    if name not in CERT:
        c = {k: NPZ[f"{name}_{k}"] for k in ("P", "S", "phi", "w")}
        c["v"] = NPZ[f"{name}_v"] if f"{name}_v" in NPZ.files else np.zeros(K)
        c["cache"] = {}
        CERT[name] = c
    return CERT[name]


def cf(c, key, *idx):
    kk = (key,) + idx
    if kk not in c["cache"]:
        val = arb(float(c[key][idx]))
        if key == "phi":
            val = val * PHI_SCALE
        if key == "P":
            val = val * P_SCALE
        c["cache"][kk] = val
    return c["cache"][kk]


def single(xv, i, c, ad, s=None, ly=False):
    """per-coordinate quantities for x in cell i. xv: D (ad=True) or arb (ad=False). Returns dict.
       s  : optional 'tau' (cell 0): tau = sqrt(h(x)/h(g1)); then h(x)=h(g1) tau^2, t_psd = tau (no log of x needed)
       ly : y-side formal linear form near y=1 (cell 43 only)."""
    if ly:
        H = Ly({"H": ONE})
        hx = H
        tl = 1 - H / HG[43]
        tp = tl
        out = {"h": hx, "tl": tl, "tp": tp}
        out["phi"] = cf(c, "phi", 43) * (1 - tl) + cf(c, "phi", 44) * tl
        out["w"] = cf(c, "w", 43) * (1 - tl) + cf(c, "w", 44) * tl
        out["v"] = cf(c, "v", 43) * (1 - tl) + cf(c, "v", 44) * tl
        out["psi"] = (ONE - t0) * H - Ly({"vH": ONE})
        return out
    if s is not None:
        hx = s * s * HG[1 if i == 0 else 43]
    elif ad:
        hx = hD(xv, 1 - xv)
    else:
        hx = hI(xv)
    gi, gi1 = G_ARB[i], G_ARB[i + 1]
    if i in (32, 33):
        tl = (xv - gi) / (gi1 - gi)
    elif s is not None and i == 0:
        tl = s * s                                  # exactly h(x)/h(g1)
    elif s is not None and i == 43:
        tl = 1 - s * s                              # exactly 1 - h(y)/h(g43)
    else:
        tl = (hx - HG[i]) / (HG[i + 1] - HG[i])
    if i == 0:
        tp = s if s is not None else (hx / HG[1]).sqrt()
    else:
        tp = tl
    out = {"h": hx, "tl": tl, "tp": tp}
    out["phi"] = cf(c, "phi", i) * (1 - tl) + cf(c, "phi", i + 1) * tl
    out["w"] = cf(c, "w", i) * (1 - tl) + cf(c, "w", i + 1) * tl
    out["v"] = cf(c, "v", i) * (1 - tl) + cf(c, "v", i + 1) * tl
    out["psi"] = (xv - t0) * hx if i >= 19 else None
    return out


def two_var(X, Y, ad, ly=False):
    """(h(s), h(r)) with s = x+y-xy, r = theta*y + (1-theta)*s  (valid for y >= x), stable near 1."""
    if ly:
        return Ly({"U": ONE}), Ly({"K": ONE})
    u = 1 - X; v = 1 - Y
    ym = Y.v.mid() if ad else Y.mid()
    if ym > 0.5:
        oms = u * v; ts = 1 - oms
        omr = th * v + omth * oms; tr = 1 - omr
    else:
        ts = X + Y - X * Y; oms = 1 - ts
        tr = th * Y + omth * ts; omr = 1 - tr
    if ad:
        return hD(ts, oms), hD(tr, omr)
    return hI_pair(ts, oms), hI_pair(tr, omr)


def G_value(name, which, X, i, Y, j, ad, sx_tau=None, ly=False, sy_tau=None, ov=None):
    """G1 (which=1) or G2 (which=2) for certificate `name`; X in cell i, Y in cell j, assuming x <= y.
       sx_tau / sy_tau : tau (cell 0) or sigma (cell 43) variables;   ly : y-side formal linear form (j must be 43).
       ov : optional dict of rigorous LOWER-BOUNDING replacements used for the diagonal corner cells:
            'h0','hr' (values replacing h(s), h(r)), 'xw','yw' (replacing x,y in the (p-x)w(y) terms),
            'xpsi','ypsi' (replacing x,y inside psi)."""
    c = cert(name)
    ov = ov or {}
    sx = single(ov.get("xpsi", X), i, c, ad, s=sx_tau)
    if ly:
        sy = single(None, 43, c, ad, ly=True)
        Y = Ly({"c": ONE, "v": -ONE})
    else:
        sy = single(ov.get("ypsi", Y), j, c, ad, s=sy_tau)
    if "h0" in ov:
        h0, hr = ov["h0"], ov["hr"]
    else:
        h0, hr = two_var(X, Y, ad, ly=ly)
    X = ov.get("xw", X)
    if not ly:
        Y = ov.get("yw", Y)
    # eps^T P eps , eps^T S eps over the 2x2 active block
    Pq = None; Sq = None
    for a, ea in ((i, 1 - sx["tp"]), (i + 1, sx["tp"])):
        for b, eb in ((j, 1 - sy["tp"]), (j + 1, sy["tp"])):
            tP = cf(c, "P", a, b) * (ea * eb)
            tS = cf(c, "S", a, b) * (ea * eb)
            Pq = tP if Pq is None else Pq + tP
            Sq = tS if Sq is None else Sq + tS
    phx, phy = sx["phi"], sy["phi"]
    if which == 1:
        return hr - Pq - phx - phy
    hx, hy = sx["h"], sy["h"]
    Qv = (lam * h0 + oml * (Pq + phx + phy) - (hx + hy) * Q(Fr(1, 2)) - Sq
          - (pl - X) * sy["w"] - (pl - Y) * sx["w"])
    half = Q(Fr(1, 2))
    if name == "Lfl":
        return Qv + Lf * (hx + hy) * half
    if name == "cs":
        px = sx["psi"]; py = sy["psi"]
        s_ps = None
        if px is not None: s_ps = px
        if py is not None: s_ps = py if s_ps is None else s_ps + py
        g2 = Qv + Lf * (hx + hy) * half
        return g2 if s_ps is None else g2 - cs_ * half * s_ps
    if name == "gt":
        return Qv - gt_ * (hx + hy) * half - (dl - hx) * sy["v"] - (dl - hy) * sx["v"]
    # chi
    return (Qv + Lf * (hx + hy) * half - chi_ * ((hx + hy) * half - Hc)
            - (hx - Hc) * sy["v"] - (hy - Hc) * sx["v"])


# ---- verification of one (certificate, inequality, cell pair) --------------------------------------
def symball(w):
    """rigorous symmetric ball [-r, r] with r = upper endpoint of the (nonnegative) ball w"""
    r = w.upper()
    return (-r).union(r)


import os
MAXDEPTH = int(os.environ.get("UC_MAXDEPTH", 34))
BUDGET = int(os.environ.get("UC_BUDGET", 2_000_000))


def run_cell(task, maxdepth=None, budget=None):
    maxdepth = MAXDEPTH if maxdepth is None else maxdepth
    budget = BUDGET if budget is None else budget
    name, which, i, j = task
    diag = (i == j)
    gi, gi1 = G_ARB[i], G_ARB[i + 1]
    gj, gj1 = G_ARB[j], G_ARB[j + 1]
    Wx = gi1 - gi
    if diag:
        # coordinates (x, d): x in [gi,gi1], d in [0, Wx]; y = x+d (must stay <= gi1)
        stack = [(0, 0, 0)]
    else:
        stack = [(0, 0, 0)]
    Wy = (gj1 - gj) if not diag else Wx
    ncert = 0; nout = 0; undecided = []; nbox = 0
    while stack:
        L, a, b = stack.pop()
        nbox += 1
        if nbox > budget:
            undecided.append(("budget", L, a, b)); break
        sc = arb(1) / arb(2 ** L)
        x0 = gi + Wx * arb(a) * sc; x1 = gi + Wx * arb(a + 1) * sc
        if diag:
            d0 = Wx * arb(b) * sc; d1 = Wx * arb(b + 1) * sc
            if (x0 + d0) > gi1:               # box entirely outside the triangle  (decided rigorously)
                nout += 1; continue
            y0 = x0 + d0; y1 = x1 + d1
            straddle = not ((x1 + d1) <= gi1)
        else:
            y0 = gj + Wy * arb(b) * sc; y1 = gj + Wy * arb(b + 1) * sc
            straddle = False
        Xb = x0.union(x1)
        ok = False
        # (a) centred form with AD
        try:
            if diag:
                Db = d0.union(d1)
                if straddle:
                    mx, md = x0, d0; rx = arb(0).union(x1 - x0); rd = arb(0).union(d1 - d0)
                else:
                    mx = (x0 + x1) / 2; md = (d0 + d1) / 2
                    rx = symball((x1 - x0) / 2); rd = symball((d1 - d0) / 2)
                Xd = D(Xb, ONE, arb(0)); Yd = D(Xb + Db, ONE, ONE)
                Gb = G_value(name, which, Xd, i, Yd, i, True)
                Gm = G_value(name, which, mx, i, mx + md, i, False)
                enc = Gm + Gb.a * rx + Gb.b * rd
            else:
                mx = (x0 + x1) / 2; my = (y0 + y1) / 2
                rx = symball((x1 - x0) / 2); ry = symball((y1 - y0) / 2)
                Xd = D(Xb, ONE, arb(0)); Yd = D(y0.union(y1), arb(0), ONE)
                Gb = G_value(name, which, Xd, i, Yd, j, True)
                Gm = G_value(name, which, mx, i, my, j, False)
                enc = Gm + Gb.a * rx + Gb.b * ry
            ok = bool(enc.lower() >= 0)
        except Exception:
            ok = False
        # (b) naive enclosure
        if not ok:
            try:
                Yb = (Xb + d0.union(d1)) if diag else y0.union(y1)
                Gn = G_value(name, which, Xb, i, Yb, i if diag else j, False)
                ok = bool(Gn.lower() >= 0)
            except Exception:
                ok = False
        if ok:
            ncert += 1; continue
        if L >= maxdepth:
            undecided.append((L, float(x0.mid()), float((y0.mid() if not diag else (x0 + d0).mid())),
                              float((x1 - x0).mid()))); continue
        for da in (0, 1):
            for db in (0, 1):
                stack.append((L + 1, 2 * a + da, 2 * b + db))
    return task, ncert, nout, nbox, undecided


def tasks_for(names):
    T = []
    for name in names:
        for which in (1, 2):
            for i in range(K - 1):
                for j in range(i, K - 1):
                    T.append((name, which, i, j))
    return T


if __name__ == "__main__":
    import multiprocessing as mp
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Lfl", "cs", "gt", "chi"]
    maxdepth = int(sys.argv[2]) if len(sys.argv) > 2 else 34
    T = tasks_for(names)
    if len(sys.argv) > 3 and sys.argv[3] == "interior":      # cells 1..42 in both coordinates
        T = [t for t in T if 1 <= t[2] and t[3] <= K - 3]
    elif len(sys.argv) > 3:                     # quick subset test: "i0:i1" cell range
        lo, hi = map(int, sys.argv[3].split(":"))
        T = [t for t in T if lo <= t[2] <= hi and lo <= t[3] <= hi]
    print(f"{len(T)} tasks, maxdepth {maxdepth}", flush=True)
    t_start = time.time()
    tot = {}; und_all = []
    with mp.Pool(min(22, len(T))) as pool:
        for (task, ncert, nout, nbox, und) in pool.imap_unordered(run_cell, [(t) for t in T], chunksize=1):
            key = (task[0], task[1])
            tt = tot.setdefault(key, [0, 0, 0, 0]); tt[0] += ncert; tt[1] += nout; tt[2] += nbox; tt[3] += len(und)
            for u in und:
                und_all.append((task, u))
            if und:
                print(f"  UNDECIDED in {task}: {len(und)} boxes, e.g. {und[:2]}", flush=True)
    print(f"\nfinished in {time.time()-t_start:.0f}s")
    for key, (nc, no, nb, nu) in sorted(tot.items()):
        print(f"{key[0]:>3} G{key[1]}: certified boxes={nc}  outside-discarded={no}  total={nb}  undecided={nu}")
    import pickle
    pickle.dump(und_all, open("arb_stage5_undecided.pkl", "wb"))
