"""Integer-only prototype of the Lean kernel checker for F42 >= 0 on the interior (mirrors lean/UCFormal/F42Int*.lean).

Fixed point: a real v is represented by an Int m meaning m / 2^P.  Intervals are (lo, hi) with lo/2^P <= v <= hi/2^P.
Natural units: Fs(x,y) = lam*(eta(s) - (1-y) eta(x) - (1-x) eta(y)) + (1-lam) eta(r),  s = x+y-xy,  r = th*y + (1-th)*s,
eta(t) = -t ln t - (1-t) ln(1-t)  (= ln2 * F42 on x <= y).
Region: a <= x <= y <= b, coordinates (x, d = y - x).  Centred form via two 1-D mean value theorems.
"""
import sys, time
from fractions import Fraction as Fr

P = 80
ONE = 1 << P
K = 26                      # series terms


def fdiv(a, b):             # floor(a/b), b > 0   (Lean Int./ for b > 0)
    return a // b


def cdiv(a, b):
    return -((-a) // b)


def lnw_bounds(A, B):
    """bounds for 2^P * ln((B+A)/(B-A)) with 0 <= A < B, A/B <= 1/3:  2 sum_{k<K} z^(2k+1)/(2k+1) + tail."""
    lo = 0; hi = 0
    num = A; den = B           # A^(2k+1), B^(2k+1)
    A2 = A * A; B2 = B * B
    for k in range(K):
        t_num = 2 * num * ONE; t_den = (2 * k + 1) * den
        lo += fdiv(t_num, t_den); hi += cdiv(t_num, t_den)
        num *= A2; den *= B2
    # tail: 2/(2K+1) z^(2K+1) / (1 - z^2)  = 2 A^(2K+1) B^2 / ((2K+1) B^(2K+1) (B^2 - A^2))
    hi += cdiv(2 * num * ONE * B2, (2 * K + 1) * den * (B2 - A2))
    return lo, hi


L2LO, L2HI = lnw_bounds(1, 3)          # 2^P ln 2


def log_pt(m):
    """m > 0 : bounds of 2^P * ln(m / 2^P)."""
    e = m.bit_length() - 1
    A = m - (1 << e); B = m + (1 << e)
    lo, hi = lnw_bounds(A, B)
    c = e - P
    if c >= 0:
        return lo + c * L2LO, hi + c * L2HI
    return lo + c * L2HI, hi + c * L2LO


# ---- interval ops -----------------------------------------------------------------------------
def add(X, Y): return (X[0] + Y[0], X[1] + Y[1])
def sub(X, Y): return (X[0] - Y[1], X[1] - Y[0])
def neg(X): return (-X[1], -X[0])


def mul(X, Y):
    p = (X[0] * Y[0], X[0] * Y[1], X[1] * Y[0], X[1] * Y[1])
    return (fdiv(min(p), ONE), cdiv(max(p), ONE))


def ln(X):
    if X[0] <= 0:
        return None
    return (log_pt(X[0])[0], log_pt(X[1])[1])


ONEI = (ONE, ONE)


def eta(T):
    U = sub(ONEI, T)
    lT = ln(T); lU = ln(U)
    if lT is None or lU is None:
        return None
    return sub(neg(mul(T, lT)), mul(U, lU))


def deta(T):
    U = sub(ONEI, T)
    lT = ln(T); lU = ln(U)
    if lT is None or lU is None:
        return None
    return sub(lU, lT)


def const(q):
    q = Fr(q)
    return (fdiv(q.numerator * ONE, q.denominator), cdiv(q.numerator * ONE, q.denominator))


LAM = const(Fr(500000000, 617114741)); OML = const(1 - Fr(500000000, 617114741))
TH = const(Fr(5302282237, 50000000000)); OMT = const(1 - Fr(5302282237, 50000000000))


def Fs(X, Y):
    """interval enclosure of Fs over X x Y (uses U*V form for 1-s)."""
    U = sub(ONEI, X); V = sub(ONEI, Y)
    S = sub(ONEI, mul(U, V))
    R = add(mul(TH, Y), mul(OMT, S))
    es, ex, ey, er = eta(S), eta(X), eta(Y), eta(R)
    if None in (es, ex, ey, er):
        return None
    k2 = sub(sub(es, mul(V, ex)), mul(U, ey))
    return add(mul(LAM, k2), mul(OML, er))


def grads(X, Y):
    U = sub(ONEI, X); V = sub(ONEI, Y)
    S = sub(ONEI, mul(U, V))
    R = add(mul(TH, Y), mul(OMT, S))
    ds, dx, dy, dr = deta(S), deta(X), deta(Y), deta(R)
    ex, ey = eta(X), eta(Y)
    if None in (ds, dx, dy, dr, ex, ey):
        return None
    Fx = add(mul(LAM, add(mul(V, sub(ds, dx)), ey)), mul(mul(OML, OMT), mul(V, dr)))
    Fy = add(mul(LAM, add(mul(U, sub(ds, dy)), ex)), mul(OML, mul(add(TH, mul(OMT, U)), dr)))
    return add(Fx, Fy), Fy


def absmax(X): return max(abs(X[0]), abs(X[1]))


# ---- region and recursion ----------------------------------------------------------------------
A_ = 3 << (P - 15)              # a = 3 * 2^-15  (< 1e-4)
B_ = ONE - A_
W_ = B_ - A_                    # = 1 - 6*2^-15, dyadic
STATS = {"eval": 0, "ok": 0, "out": 0}


def box(L, i, j):
    # exact as long as P >= L + 15
    x0 = A_ + (W_ * i >> L); x1 = A_ + (W_ * (i + 1) >> L)
    d0 = W_ * j >> L; d1 = W_ * (j + 1) >> L
    return x0, x1, d0, d1


def in_unit(T): return T[0] > 0 and T[1] < ONE


def Sof(X, Y): return sub(ONEI, mul(sub(ONEI, X), sub(ONEI, Y)))
def Rof(X, Y): return add(mul(TH, Y), mul(OMT, Sof(X, Y)))
def valid(X, Y): return in_unit(X) and in_unit(Y) and in_unit(Sof(X, Y)) and in_unit(Rof(X, Y))


def check_box(x0, x1, d0, d1):
    """mirrors F42Comp.boxOk"""
    STATS["eval"] += 1
    X = (x0, x1); Y = (x0 + d0, x1 + d1)
    mx = (x0 + x1) // 2; md = (d0 + d1) // 2
    Mi = (mx, mx); Ni = (mx + md, mx + md)
    hx = max(mx - x0, x1 - mx); hd = max(md - d0, d1 - md)
    if not (x0 <= x1 and d0 <= d1 and valid(X, Y) and valid(Mi, Ni)):
        return False
    Gm = Fs(Mi, Ni)
    Gx, Gd = grads(X, Y)
    return absmax(Gx) * hx + absmax(Gd) * hd < Gm[0] * ONE


def chk(L, i, j, fuel):
    x0, x1, d0, d1 = box(L, i, j)
    if x0 + d0 > B_:
        STATS["out"] += 1
        return True
    if check_box(x0, x1, d0, d1):
        STATS["ok"] += 1
        return True
    if fuel == 0:
        print("FAIL at", L, i, j, file=sys.stderr)
        return False
    return all(chk(L + 1, 2 * i + a, 2 * j + b, fuel - 1) for a in (0, 1) for b in (0, 1))


def sub_task(args):
    Ls, i, j, fuel = args
    STATS.update(eval=0, ok=0, out=0)
    t = time.time()
    r = chk(Ls, i, j, fuel)
    return (i, j, r, dict(STATS), time.time() - t)


if __name__ == "__main__":
    import multiprocessing as mp
    Ls = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    fuel = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    # sanity: ln2 and a log value
    print("ln2 bounds width (ulp):", L2HI - L2LO, " ln2 ~", L2LO / ONE)
    lo, hi = log_pt(ONE // 3); print("ln(1/3) ~", lo / ONE, hi / ONE, " width", hi - lo)
    tasks = [(Ls, i, j, fuel) for i in range(2 ** Ls) for j in range(2 ** Ls)]
    t0 = time.time()
    with mp.Pool(20) as pool:
        res = pool.map(sub_task, tasks)
    ok = all(r[2] for r in res)
    tot = {k: sum(r[3][k] for r in res) for k in ("eval", "ok", "out")}
    worst = max(res, key=lambda r: r[3]["eval"])
    print(f"ALL OK: {ok}   totals {tot}   wall {time.time()-t0:.0f}s   heaviest subtask {worst[:2]} evals {worst[3]['eval']}")
    import json
    json.dump({"Ls": Ls, "fuel": fuel, "evals": {f"{r[0]},{r[1]}": r[3]["eval"] for r in res}},
              open(f"f42_int_evals_L{Ls}.json", "w"))
