"""strips + corner (43,43) with relaxation  h(s) >= (1-x) h(y),  h(r) >= (th + (1-th)(1-x)) h(y)  (valid for y >= 1/2)."""
import sys, time
from bd_proto import *

def relax(F, which):
    """replace the h(s) (G2) / h(r) (G1) atom by its lower bound; coefficient of that atom is a positive constant"""
    k = HR if which == 1 else HS
    lam = F.a[k]
    R = Quad(F.c, list(F.a), [list(r) for r in F.q]); R.a[k] = ZERO
    # lower bound L = hy - x hy (s)  or  hy - (1-th) x hy  (r)
    R.a[HY] = add(R.a[HY], lam)
    cx = lam if which == 2 else mul(lam, P.omth)
    R.q[X_][HY] = sub(R.q[X_][HY], cx)
    return R

def atoms_d(i, x0, x1, d0, d1):
    gi1 = gq[i + 1]
    y0 = x0 + d0; y1 = min(x1 + d1, gi1)
    return atoms(i, i, x0, x1, y0, y1)

def run(task, maxd=90, budget=100000):
    name, w, i, j = task
    F = coeffs(name, w, i, j)
    Fs = [F] + ([relax(F, w)] if j == 43 else [])
    diag = i == j
    W = gq[i + 1] - gq[i]
    def test(b):
        if diag:
            x0, x1, d0, d1 = b
            if x0 + d0 > gq[i + 1]: return 1
            Z = atoms_d(i, x0, x1, d0, d1)
        else:
            Z = atoms(i, j, *b)
        return max(box_lower(G, Z) for G in Fs)
    root = (gq[i], gq[i + 1], Fr(0), W) if diag else (gq[i], gq[i + 1], gq[j], gq[j + 1])
    st = [(root, 0)]; n = 0; fails = []
    while st:
        b, d = st.pop(); n += 1
        if n > budget: return n, ["budget"]
        if test(b) >= 0: continue
        if d >= maxd: fails.append(tuple(float(t) for t in b)); continue
        x0, x1, y0, y1 = b; xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        cx = [test((x0, xm, y0, y1)), test((xm, x1, y0, y1))]
        cy = [test((x0, x1, y0, ym)), test((x0, x1, ym, y1))]
        px = sum(c >= 0 for c in cx); py = sum(c >= 0 for c in cy)
        if (px, min(cx)) >= (py, min(cy)): st += [((x0, xm, y0, y1), d + 1), ((xm, x1, y0, y1), d + 1)]
        else: st += [((x0, x1, y0, ym), d + 1), ((x0, x1, ym, y1), d + 1)]
    return n, fails

if __name__ == "__main__":
    for t in sys.argv[1:]:
        t = tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":")))
        t0 = time.time(); n, f = run(t)
        print(t, "boxes", n, "fails", len(f), f[:2], f"{time.time()-t0:.1f}s", flush=True)
