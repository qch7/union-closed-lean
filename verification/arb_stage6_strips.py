"""Arb rigorous verification of G1_r, G2_r >= 0 on the strips next to the singular edges x=0 (cell 0) and y=1 (cell 43),
for the off-diagonal cell pairs (0,j) j=1..43 and (i,43) i=1..42.  (Diagonal corner cells (0,0),(43,43): stage 7.)

Box modes (x in [x0,x1], y in [y0,y1], x<=y):
  regular            : AD + centred form (stage 5).
  x-edge (x0 = 0)    : tau = sqrt(h(x)/h(g1)) mode.  x is a PARAMETER ball [0,x1] (naive enclosure, no gradient in x),
                       AD only in y:   G in G(Xball, y_m) + dG/dy (box) * (y - y_m).
  y-edge (y1 = 1)    : G(x,y) = c(x) + sum_k a_k(x) f_k(v),  v = 1-y,  f_k in {h(v), v, v h(v), h(kappa v), h((1-x) v)}
                       (formal linear form Ly).  All f_k are >= 0 and increasing on [0, v1], so
                       G >= c(x) + sum_k min(0, a_k) * f_k(v1).   c(x) bounded by a centred form in x.
  corner (both)      : same as y-edge with x-quantities in tau mode (naive in x).
Anisotropic bisection: the axis is chosen from the dominant error source.  Boxes still undecided at the depth/budget limit
are RECORDED, not hidden.
"""
import sys, os, time, pickle, importlib.util
from fractions import Fraction as Fr
from flint import arb, ctx

ctx.prec = 160
_spec = importlib.util.spec_from_file_location("s5", os.path.join(os.path.dirname(os.path.abspath(__file__)), "arb_stage5_pointwise.py"))
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)
ctx.prec = 160
ONE = S.ONE
K = S.K
GQ = S.gq
MAXLEVEL = int(os.environ.get("UC_MAXLEVEL", 110))
BUDGET = int(os.environ.get("UC_BUDGET", 3_000_000))


def Qa(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


def absup(g):
    return float(g.abs_upper().upper()) if hasattr(g, "abs_upper") else float(max(abs(g.lower()), abs(g.upper())).upper())


def hint_xy(cx, cy):
    return "x" if cx >= cy else "y"


# ---- evaluation modes ------------------------------------------------------------------------------
def eval_regular(name, which, i, j, x0, x1, y0, y1):
    Xb = x0.union(x1); Yb = y0.union(y1)
    mx = (x0 + x1) / 2; my = (y0 + y1) / 2
    rx = S.symball((x1 - x0) / 2); ry = S.symball((y1 - y0) / 2)
    try:
        Gb = S.G_value(name, which, S.D(Xb, ONE, arb(0)), i, S.D(Yb, arb(0), ONE), j, True)
        Gm = S.G_value(name, which, mx, i, my, j, False)
        enc = Gm + Gb.a * rx + Gb.b * ry
        if bool(enc.lower() >= 0):
            return True, None
        cx = absup(Gb.a) * float(rx.upper()); cy = absup(Gb.b) * float(ry.upper())
        return False, hint_xy(cx, cy)
    except Exception:
        pass
    try:
        Gn = S.G_value(name, which, Xb, i, Yb, j, False)
        if bool(Gn.lower() >= 0):
            return True, None
    except Exception:
        pass
    return False, hint_xy(float((x1 - x0).upper()), float((y1 - y0).upper()))


def eval_xedge(name, which, j, x1, y0, y1):
    """x in [0,x1] (cell 0), y in [y0,y1] regular (j in 1..43, y not touching 1)."""
    Xb = arb(0).union(x1)
    tau_b = arb(0).union((S.h_exact_pt(x1) / S.HG[1]).sqrt())
    Yb = y0.union(y1); my = (y0 + y1) / 2; ry = S.symball((y1 - y0) / 2)
    try:
        Gb = S.G_value(name, which, S.D(Xb, arb(0), arb(0)), 0, S.D(Yb, arb(0), ONE), j, True,
                       sx_tau=S.D(tau_b, arb(0), arb(0)))
        Gm = S.G_value(name, which, Xb, 0, my, j, False, sx_tau=tau_b)
        enc = Gm + Gb.b * ry
        if bool(enc.lower() >= 0):
            return True, None
        eX = float(Gm.rad()); eY = absup(Gb.b) * float(ry.upper())
        return False, hint_xy(eX, eY)
    except Exception:
        return False, hint_xy(float(x1.upper()), float((y1 - y0).upper()))


def _lo(Lc, k):
    ck = Lc.get(k)
    if ck is None:
        return None
    return (ck.v if isinstance(ck, S.D) else ck).lower()


def strip_bound(Lc, c_lb, v1, u_lo):
    """Rigorous lower bound of  c + a_H h(v) + a_v v + a_vH v h(v) + a_K h(kappa v) + a_U h(u v)  over v in [0,v1],
    x with 1-x >= u_lo, given a lower bound c_lb of c(x).  Uses (all valid for 0 <= v <= v1 < 1/2):
        h(c v) >= c h(v) (0<=c<=1, concavity),  h(c v) <= h(v),  v <= h(v)/log2(1/v1),  v h(v) <= v1 h(v),  h increasing.
    so that the singular part is >= h(v)*B,  and hence >= min(0,B)*h(v1)."""
    hv1 = S.h_exact_pt(v1)
    kap_lo = S.th + S.omth * u_lo
    L1 = (ONE / v1).log() / S.LN2
    B = arb(0)
    lo = _lo(Lc, "H")
    if lo is not None:
        B = B + lo
    for k, c_lo in (("K", kap_lo), ("U", u_lo)):
        lo = _lo(Lc, k)
        if lo is not None:
            B = B + (lo * c_lo if lo >= 0 else lo)
    lo = _lo(Lc, "v")
    if lo is not None and lo < 0:
        B = B + lo / L1
    lo = _lo(Lc, "vH")
    if lo is not None and lo < 0:
        B = B + lo * v1
    if B >= 0:
        return c_lb
    return c_lb + B * hv1


def eval_yedge(name, which, i, x0, x1, v1):
    """x in [x0,x1] (cell i, x0>0 if i==0), y in [1-v1, 1]."""
    Xb = x0.union(x1); mx = (x0 + x1) / 2; rx = S.symball((x1 - x0) / 2)
    try:
        Lb = S.G_value(name, which, S.D(Xb, ONE, arb(0)), i, None, 43, True, ly=True)
        Lm = S.G_value(name, which, mx, i, None, 43, False, ly=True)
        cD = Lb.c["c"]; cm = Lm.c["c"]
        gradc = cD.a if isinstance(cD, S.D) else arb(0)
        c_enc = cm + gradc * rx
        lower = strip_bound(Lb.c, c_enc.lower(), v1, ONE - x1)
        if bool(lower >= 0):
            return True, None
        return False, ("y" if bool(c_enc.lower() > 0) else "x")
    except Exception:
        return False, "y"


_CQ = {}


def c_quadratic(name, which):
    """In cell 0 the constant term c(x)=G(x,1) is, as a function of tau, exactly  A + B tau + C tau^2  (+ the explicit term
    -(p-x) w_44 which is >= its value at x=0 because w_44 >= 0).  A,B,C are extracted EXACTLY from tau = 0, 1, -1."""
    key = (name, which)
    if key not in _CQ:
        zero = arb(0)
        A = S.G_value(name, which, zero, 0, None, 43, False, sx_tau=zero, ly=True).c["c"]
        # B = dc/dtau at tau = 0 (forward-mode AD: exact, no cancellation of equal balls)
        Ld = S.G_value(name, which, S.D(zero, zero, zero), 0, None, 43, True, sx_tau=S.D(zero, ONE, zero), ly=True)
        cD = Ld.c["c"]
        B = cD.a if isinstance(cD, S.D) else arb(0)
        c1 = S.G_value(name, which, zero, 0, None, 43, False, sx_tau=ONE, ly=True).c["c"]
        C = c1 - A - B
        assert float(S.cert(name)["w"][44]) >= 0
        _CQ[key] = (A, B, C)
    return _CQ[key]


def eval_corner(name, which, x1, v1):
    """x in [0,x1] (cell 0), y in [1-v1,1].  c(x) >= A + min(0,B) T + min(0,C) T^2 with T = tau_hi (exact polynomial form)."""
    Xb = arb(0).union(x1)
    tau_hi = (S.h_exact_pt(x1) / S.HG[1]).sqrt()
    T = tau_hi.upper()
    tau_b = arb(0).union(tau_hi)
    try:
        A, B, C = c_quadratic(name, which)
        c_lb = A.lower()
        lb = B.lower()
        if lb < 0: c_lb = c_lb + lb * T
        lc = C.lower()
        if lc < 0: c_lb = c_lb + lc * T * T
        Lb = S.G_value(name, which, Xb, 0, None, 43, False, sx_tau=tau_b, ly=True)
        lower = strip_bound(Lb.c, c_lb, v1, ONE - x1)
        if bool(lower >= 0):
            return True, None
        return False, ("y" if bool(c_lb > 0) else "x")
    except Exception:
        return False, "y"


# ---- recursion over a cell pair ------------------------------------------------------------------------
def run_pair(task):
    name, which, i, j = task
    gi, gi1, gj, gj1 = GQ[i], GQ[i + 1], GQ[j], GQ[j + 1]
    Wx, Wy = gi1 - gi, gj1 - gj
    stack = [(0, 0, 0, 0)]
    ncert = 0; nbox = 0; und = []
    while stack:
        La, a, Lb, b = stack.pop()
        nbox += 1
        if nbox > BUDGET:
            und.append(("budget", La, a, Lb, b)); break
        x0q = gi + Wx * Fr(a, 2 ** La); x1q = gi + Wx * Fr(a + 1, 2 ** La)
        y0q = gj + Wy * Fr(b, 2 ** Lb); y1q = gj + Wy * Fr(b + 1, 2 ** Lb)
        xedge = (i == 0 and a == 0)
        yedge = (j == 43 and b == 2 ** Lb - 1)
        x0, x1, y0, y1 = Qa(x0q), Qa(x1q), Qa(y0q), Qa(y1q)
        if xedge and yedge:
            ok, hint = eval_corner(name, which, x1, Qa(1 - y0q))
        elif xedge:
            ok, hint = eval_xedge(name, which, j, x1, y0, y1)
        elif yedge:
            ok, hint = eval_yedge(name, which, i, x0, x1, Qa(1 - y0q))
        else:
            ok, hint = eval_regular(name, which, i, j, x0, x1, y0, y1)
        if ok:
            ncert += 1
            continue
        if hint == "x" and La >= MAXLEVEL or hint == "y" and Lb >= MAXLEVEL:
            und.append((float(x0q), float(x1q), float(1 - y0q if yedge else y0q), float(y1q), La, Lb,
                        "corner" if (xedge and yedge) else ("xedge" if xedge else ("yedge" if yedge else "reg"))))
            continue
        if hint == "x":
            stack.append((La + 1, 2 * a, Lb, b)); stack.append((La + 1, 2 * a + 1, Lb, b))
        else:
            stack.append((La, a, Lb + 1, 2 * b)); stack.append((La, a, Lb + 1, 2 * b + 1))
    return task, ncert, nbox, und


def tasks_for(names):
    T = []
    for name in names:
        for which in (1, 2):
            for j in range(1, K - 1):
                T.append((name, which, 0, j))            # (0,j), j=1..43  (includes (0,43))
            for i in range(1, K - 2):
                T.append((name, which, i, K - 2))        # (i,43), i=1..42
    return T


if __name__ == "__main__":
    import multiprocessing as mp
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Lfl", "cs", "gt", "chi"]
    T = tasks_for(names)
    if len(sys.argv) > 2 and sys.argv[2] != "all":
        sel = set(sys.argv[2].split(","))        # e.g. "0:5,43:5"  -> pairs (0,5) and (43,5)... use i:j
        T = [t for t in T if f"{t[2]}:{t[3]}" in sel]
    print(f"{len(T)} tasks, MAXLEVEL {MAXLEVEL}, BUDGET {BUDGET}", flush=True)
    t_start = time.time(); tot = {}; und_all = []
    with mp.Pool(min(22, len(T))) as pool:
        for task, ncert, nbox, und in pool.imap_unordered(run_pair, T, chunksize=1):
            key = (task[0], task[1]); tt = tot.setdefault(key, [0, 0, 0]); tt[0] += ncert; tt[1] += nbox; tt[2] += len(und)
            und_all += [(task, u) for u in und]
            if und:
                print(f"  UNDECIDED in {task}: {len(und)} boxes e.g. {und[:2]}", flush=True)
    print(f"\nfinished in {time.time()-t_start:.0f}s")
    for key, (nc, nb, nu) in sorted(tot.items()):
        print(f"{key[0]:>3} G{key[1]}: certified boxes={nc}  total={nb}  undecided={nu}")
    pickle.dump(und_all, open("arb_stage6_undecided.pkl", "wb"))
