"""Estimate: how many boxes does a purely NAIVE (zeroth-order) interval check need on the strips (0,j), (i,43)?"""
import sys, os, time, importlib.util
from fractions import Fraction as Fr
from flint import arb, ctx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("s5", os.path.join(ROOT, "arb_stage5_pointwise.py"))
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
ctx.prec = 120
GQ = S.gq
def Qa(q): q = Fr(q); return arb(q.numerator) / arb(q.denominator)
def naive(name, w, i, j, x0, x1, y0, y1):
    Xb = Qa(x0).union(Qa(x1)); Yb = Qa(y0).union(Qa(y1))
    tau = None
    if i == 0:
        tau = (S.h_exact_pt(Qa(x0)) / S.HG[1]).sqrt().union((S.h_exact_pt(Qa(x1)) / S.HG[1]).sqrt())
    try:
        G = S.G_value(name, w, Xb, i, Yb, j, False, sx_tau=tau)
        return bool(G.lower() >= 0), G
    except Exception as e:
        return False, None
def run(task, maxd=40, budget=200000):
    name, w, i, j = task
    gi, gi1, gj, gj1 = GQ[i], GQ[i+1], GQ[j], GQ[j+1]
    st = [(gi, gi1, gj, gj1, 0)]; n = 0; fails = []
    while st:
        x0, x1, y0, y1, d = st.pop(); n += 1
        if n > budget: return n, ["budget"]
        ok, G = naive(name, w, i, j, x0, x1, y0, y1)
        if ok: continue
        if d >= maxd: fails.append((float(x0), float(x1), float(y0), float(y1))); continue
        xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        st += [(x0, xm, y0, ym, d+1), (x0, xm, ym, y1, d+1), (xm, x1, y0, ym, d+1), (xm, x1, ym, y1, d+1)]
    return n, fails
if __name__ == "__main__":
    tasks = [tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":"))) for t in sys.argv[1:]]
    for t in tasks:
        t0 = time.time(); n, f = run(t)
        print(t, "boxes", n, "fails", len(f), f[:2], f"{time.time()-t0:.1f}s", flush=True)
